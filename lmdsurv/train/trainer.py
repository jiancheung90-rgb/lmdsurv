"""Train LMD-Surv with patient-level nested splits.

Each run fits preprocessing statistics on the training partition, selects a
checkpoint by inner validation, and saves predictions for the designated folds.
The pretreatment objective shares encoders and uses training-eligible cases only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from ..config import FORCED_HORIZONS_DAYS, REGIONS, Paths, get_paths
from ..datasets import Q_DIM, CropStore, DataConfig, FeatureTables, LandmarkDataset, load_cohort, prepare_batch
from ..models import (
    LMDSurvConfig,
    LossConfig,
    build_model,
    collate_samples,
    compute_objective,
    count_parameters,
    risk_from_outputs,
    survival_from_outputs,
)
from ..models.heads import cumulative_hazard_risk
from ..survival.discrete import interpolate_survival, ipcw_training_weights
from ..survival.metrics import CensoringKM, cumulative_dynamic_auc, integrated_brier_score, uno_cindex
from ..survival.splits import make_or_load_splits
from .augment import AugmentConfig, GPUAugmenter
from .pretreatment import DATA_SETTINGS as BASELINE_AUX_DATA_SETTINGS
from .pretreatment import LOSS_SETTINGS as BASELINE_AUX_LOSS_SETTINGS
from .pretreatment import BaselineAuxiliary, validate_baseline_aux_settings, without_settings

logger = logging.getLogger("lmdsurv.train.trainer")

MODEL_CONFIG_CLASSES = {"lmdsurv": LMDSurvConfig}

#: Defaults of a run configuration; YAML files override any subset of these keys.
DEFAULT_CONFIG: dict[str, Any] = {
    "name": None,
    "variant": None,
    "model": "lmdsurv",
    "description": "",
    "seed": 0,
    "model_config": {},
    "loss": {"lambda_dt": 1.0, "lambda_cox": 0.5, "lambda_aux": 0.1,
             "lambda_wd": 0.0, "ipcw": False},
    "data": DataConfig().to_dict(),
    "train": {
        "epochs": 150,
        "min_epochs": 10,
        "patience": 25,
        "min_delta": 1e-4,
        "monitor": "val_ibs",
        "batch_size": 8,
        "eval_batch_size": 16,
        "lr": 3e-4,
        "weight_decay": 1e-2,
        "betas": [0.9, 0.999],
        "warmup_epochs": 5,
        "min_lr_ratio": 0.02,
        "grad_clip": 1.0,
        "amp": "bf16",
        "init_baseline": True,
        "ipcw_horizon": None,
        "deterministic": False,
        "cudnn_benchmark": False,
        "max_nonfinite_steps": 20,
        "augment": AugmentConfig().to_dict(),
    },
    "eval": {
        "grid_start_days": 30.0,
        "grid_step_days": 30.0,
        "grid_max_days": 2160.0,
        "forced_days": list(FORCED_HORIZONS_DAYS),
        "auc_horizon_days": 365.25,
        "risk_source": "auto",
        "log_test_curves": False,
    },
}

MONITORS = {"val_ibs": "min", "val_loss": "min", "val_cindex": "max", "val_composite": "min",
            "val_composite_auc": "min"}
#: Monitors that combine several validation metrics.
COMPOSITE_MONITORS = ("val_composite", "val_composite_auc")

#: Optional training settings, read with these defaults. They are deliberately not part of
#: :data:`DEFAULT_CONFIG`: configurations that do not set them keep their hash and run identifiers.
OPTIONAL_TRAIN_SETTINGS: dict[str, Any] = {"composite_weight": 0.2, "composite_auc_weight": 0.2,
                                           "min_best_epoch": 0}
#: Optional ``eval`` settings (test-time augmentation, :class:`TestTimeAugmentation`); also outside
#: :data:`DEFAULT_CONFIG`.
OPTIONAL_EVAL_SETTINGS: dict[str, Any] = {"tta_passes": 0, "tta_max_translation_vox": 2.0, "tta_pet_jitter": 0.05}


@dataclass(frozen=True)
class EarlyStopping:
    """Best-epoch selection and early-stopping criterion of a run (the ``train`` section).

    ``monitor`` is one of :data:`MONITORS`: ``val_ibs`` and ``val_loss`` (lower is better),
    ``val_cindex`` (higher is better), ``val_composite = val_ibs - composite_weight *
    (val_cindex - 0.5)`` or ``val_composite_auc = val_composite - composite_auc_weight *
    (val_auc_1y - 0.5)`` (lower is better; non-finite when any metric involved is undefined). An epoch
    becomes the best epoch when its monitored value improves on the best one by more than
    ``min_delta`` (a finite value always replaces a non-finite best; the first eligible epoch is
    taken when no value is finite). Epochs before ``min_best_epoch`` are never selected and do not
    count towards ``patience``. Training stops before epoch ``e`` once a best epoch exists,
    ``patience`` eligible epochs passed without improvement and ``e > min_epochs``.
    """

    monitor: str = "val_ibs"
    composite_weight: float = OPTIONAL_TRAIN_SETTINGS["composite_weight"]
    min_best_epoch: int = OPTIONAL_TRAIN_SETTINGS["min_best_epoch"]
    min_epochs: int = 10
    patience: int = 25
    min_delta: float = 1e-4
    composite_auc_weight: float = OPTIONAL_TRAIN_SETTINGS["composite_auc_weight"]

    def __post_init__(self) -> None:
        if self.monitor not in MONITORS:
            raise ValueError(f"train.monitor must be one of {tuple(MONITORS)}")
        if not (math.isfinite(self.composite_weight) and self.composite_weight >= 0):
            raise ValueError("train.composite_weight must be a non-negative number")
        if not (math.isfinite(self.composite_auc_weight) and self.composite_auc_weight >= 0):
            raise ValueError("train.composite_auc_weight must be a non-negative number")
        if self.min_best_epoch < 0:
            raise ValueError("train.min_best_epoch must be non-negative")

    @classmethod
    def from_train_config(cls, tcfg: Mapping[str, Any]) -> EarlyStopping:
        """Criterion of a resolved ``train`` section (optional keys take their defaults)."""
        mbe = tcfg.get("min_best_epoch", OPTIONAL_TRAIN_SETTINGS["min_best_epoch"])
        if isinstance(mbe, bool) or float(mbe) != int(float(mbe)):
            raise ValueError("train.min_best_epoch must be an integer")
        return cls(monitor=str(tcfg["monitor"]),
                   composite_weight=float(tcfg.get("composite_weight", OPTIONAL_TRAIN_SETTINGS["composite_weight"])),
                   min_best_epoch=int(float(mbe)), min_epochs=int(tcfg["min_epochs"]),
                   patience=int(tcfg["patience"]), min_delta=float(tcfg["min_delta"]),
                   composite_auc_weight=float(tcfg.get("composite_auc_weight",
                                                       OPTIONAL_TRAIN_SETTINGS["composite_auc_weight"])))

    @property
    def mode(self) -> str:
        """``"min"`` or ``"max"``."""
        return MONITORS[self.monitor]

    def composite(self, val_ibs: Any, val_cindex: Any) -> float:
        """``val_ibs - composite_weight * (val_cindex - 0.5)`` (NaN when either is undefined)."""
        ibs, c = _finite_or_none(val_ibs), _finite_or_none(val_cindex)
        if ibs is None or c is None:
            return float("nan")
        return ibs - self.composite_weight * (c - 0.5)

    def composite_auc(self, val_ibs: Any, val_cindex: Any, val_auc_1y: Any) -> float:
        """``val_ibs - composite_weight * (val_cindex - 0.5) - composite_auc_weight * (val_auc_1y - 0.5)``
        (NaN when any of the three is undefined)."""
        auc = _finite_or_none(val_auc_1y)
        base = self.composite(val_ibs, val_cindex)
        if auc is None or not math.isfinite(base):
            return float("nan")
        return base - self.composite_auc_weight * (auc - 0.5)

    def value(self, record: Mapping[str, Any]) -> float:
        """Monitored value of one epoch record (NaN when absent)."""
        if self.monitor == "val_composite":
            return self.composite(record.get("val_ibs"), record.get("val_cindex"))
        if self.monitor == "val_composite_auc":
            return self.composite_auc(record.get("val_ibs"), record.get("val_cindex"), record.get("val_auc_1y"))
        value = record.get(self.monitor, float("nan"))
        return float("nan") if value is None else value

    def eligible(self, epoch: int) -> bool:
        """Whether ``epoch`` may be selected as the best epoch."""
        return epoch >= self.min_best_epoch

    def improves(self, value: float, best: Mapping[str, Any] | None) -> bool:
        """Whether ``value`` improves on the ``best`` epoch record (``None``: no best epoch yet)."""
        if math.isfinite(value):
            if best is None or best.get("value") is None or not math.isfinite(best["value"]):
                return True
            if self.mode == "min":
                return value < best["value"] - self.min_delta
            return value > best["value"] + self.min_delta
        return best is None

    def should_stop(self, epoch: int, best: Mapping[str, Any] | None, bad_epochs: int) -> bool:
        """Whether training stops before ``epoch``."""
        return best is not None and bad_epochs >= self.patience and epoch > self.min_epochs

    def to_dict(self) -> dict[str, Any]:
        """Criterion as recorded in ``meta.json["early_stopping"]``."""
        d: dict[str, Any] = {"monitor": self.monitor, "mode": self.mode}
        if self.monitor == "val_composite":
            d["composite_weight"] = self.composite_weight
            d["definition"] = "val_ibs - composite_weight * (val_cindex - 0.5)"
        elif self.monitor == "val_composite_auc":
            d["composite_weight"] = self.composite_weight
            d["composite_auc_weight"] = self.composite_auc_weight
            d["definition"] = ("val_ibs - composite_weight * (val_cindex - 0.5) "
                               "- composite_auc_weight * (val_auc_1y - 0.5)")
        d.update(min_best_epoch=self.min_best_epoch, min_epochs=self.min_epochs, patience=self.patience,
                 min_delta=self.min_delta)
        return d


# --------------------------------------------------------------------------- configuration
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive dictionary merge; ``override`` wins, nested mappings are merged."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a run configuration over :data:`DEFAULT_CONFIG` and fill derived fields."""
    cfg = deep_merge(DEFAULT_CONFIG, config)
    cfg.pop("base", None)
    model = str(cfg["model"]).lower()
    if model not in MODEL_CONFIG_CLASSES:
        raise KeyError(f"unknown model {cfg['model']!r}; available: {tuple(MODEL_CONFIG_CLASSES)}")
    cfg["model"] = model
    cfg["name"] = str(cfg.get("name") or model)
    if cfg["train"]["monitor"] not in MONITORS:
        raise ValueError(f"train.monitor must be one of {tuple(MONITORS)}")
    stopper = EarlyStopping.from_train_config(cfg["train"])
    if stopper.min_best_epoch > int(cfg["train"]["epochs"]):
        raise ValueError("train.min_best_epoch exceeds train.epochs")
    validate_baseline_aux_settings(cfg)
    TestTimeAugmentation.from_eval_config(cfg["eval"])
    if cfg["eval"]["risk_source"] not in ("auto", "cox", "cumhaz"):
        raise ValueError("eval.risk_source must be 'auto', 'cox' or 'cumhaz'")
    unknown = set(cfg["model_config"] or {}) - {f.name for f in fields(LMDSurvConfig)}
    if unknown:
        raise ValueError(f"Unknown model_config settings: {sorted(unknown)}")
    return cfg


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Stable hash of a resolved configuration (ignores the free-text description)."""
    payload = {k: v for k, v in cfg.items() if k != "description"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


_HB_ALIASES = ("hb", "final", "honest_broker")
_INNER_SPEC = re.compile(r"^inner_?(\d+)$")
_OUTER_SPEC = re.compile(r"^f?(\d+)(?:_?v(\d+))?$")


def normalise_fold(fold: int | str) -> int | str:
    """Canonical fold specification.

    Returns the outer fold index (``3``, ``"3"``, ``"f03"``), ``"f<kk>_v<j>"`` for an outer fold
    with an explicit inner validation fold (``"f03_v2"``, ``"3_v2"``, ``"f3v2"``), ``"hb"``
    (``"final"``, ``"honest_broker"``) or ``"inner<k>"``.
    """
    if isinstance(fold, (bool, np.bool_)):
        raise ValueError(f"invalid fold specification {fold!r}")
    if isinstance(fold, (int, np.integer)):
        if int(fold) < 0:
            raise ValueError(f"outer fold index must be non-negative, got {fold}")
        return int(fold)
    text = str(fold).strip().lower()
    if text in _HB_ALIASES:
        return "hb"
    m = _INNER_SPEC.match(text)
    if m:
        return f"inner{int(m.group(1))}"
    m = _OUTER_SPEC.match(text)
    if m:
        k = int(m.group(1))
        return k if m.group(2) is None else f"f{k:02d}_v{int(m.group(2))}"
    raise ValueError(f"unrecognised fold specification {fold!r} (expected k, 'f<kk>_v<j>', 'hb' or 'inner<k>')")


@dataclass(frozen=True)
class FoldSpec:
    """Parsed fold specification.

    ``kind`` is ``"outer"`` (``index`` = outer fold), ``"hb"`` or ``"inner"`` (``index`` = the
    'final' inner fold used for validation). ``val_fold`` is an explicit inner validation fold
    (``None``: ``data.inner_val_fold`` of the configuration).
    """

    kind: str
    index: int | None = None
    val_fold: int | None = None

    @classmethod
    def parse(cls, fold: "int | str | FoldSpec") -> "FoldSpec":
        if isinstance(fold, FoldSpec):
            return fold
        f = normalise_fold(fold)
        if f == "hb":
            return cls("hb")
        if isinstance(f, int):
            return cls("outer", f)
        if f.startswith("inner"):
            k = int(f[len("inner"):])
            return cls("inner", k, k)
        k, j = f[1:].split("_v")
        return cls("outer", int(k), int(j))

    @property
    def dataset_fold(self) -> int | str:
        """Fold argument of :class:`lmdsurv.datasets.LandmarkDataset` (``"hb"``: 'final' inner split)."""
        return int(self.index) if self.kind == "outer" else "hb"  # type: ignore[arg-type]

    @property
    def tests_honest_broker(self) -> bool:
        """Whether the held-out (test) role is the honest-broker partition."""
        return self.kind != "outer"

    def val_fold_for(self, inner_val_fold: int = 0) -> int:
        return int(inner_val_fold) if self.val_fold is None else int(self.val_fold)

    def part(self, inner_val_fold: int = 0) -> str:
        """Run-identifier component (``f03``, ``f03_v2``, ``hb``, ``inner2``)."""
        if self.kind == "hb":
            return "hb"
        if self.kind == "inner":
            return f"inner{self.index}"
        j = self.val_fold_for(inner_val_fold)
        return f"f{int(self.index):02d}" + ("" if j == 0 else f"_v{j}")  # type: ignore[arg-type]

    def meta_fold(self, inner_val_fold: int = 0) -> int | str:
        """``fold`` value of ``meta.json``: an integer only for default outer runs (``j = 0``)."""
        if self.kind == "outer" and self.val_fold_for(inner_val_fold) == 0:
            return int(self.index)  # type: ignore[arg-type]
        return self.part(inner_val_fold)


def apply_fold_spec(cfg: Mapping[str, Any], fold: int | str | FoldSpec) -> tuple[dict[str, Any], FoldSpec]:
    """Configuration with the validation fold of ``fold`` applied, and the parsed specification.

    ``"f<kk>_v<j>"`` and ``"inner<k>"`` set ``data.inner_val_fold`` (to ``j`` and ``k``); outer
    indices and ``"hb"`` leave the configuration unchanged, so the configuration hash of every
    default run is unaffected.
    """
    spec = FoldSpec.parse(fold)
    out = copy.deepcopy(dict(cfg))
    data = dict(out.get("data") or {})
    if spec.val_fold is not None:
        current = data.get("inner_val_fold", 0)
        if current != spec.val_fold:
            logger.debug("fold %s: data.inner_val_fold %s -> %d", spec.part(), current, spec.val_fold)
        data["inner_val_fold"] = int(spec.val_fold)
    n_inner = int(data.get("n_inner", DataConfig.n_inner))
    n_outer = int(data.get("n_outer", DataConfig.n_outer))
    j = int(data.get("inner_val_fold", 0))
    if not 0 <= j < n_inner:
        raise ValueError(f"inner validation fold {j} outside 0..{n_inner - 1}")
    if spec.kind == "outer" and not 0 <= int(spec.index) < n_outer:  # type: ignore[arg-type]
        raise ValueError(f"outer fold {spec.index} outside 0..{n_outer - 1}")
    out["data"] = data
    return out, spec


def _validate_run_id(run_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Start run identifiers with a letter or digit and use only letters, digits, . _ or -")


def run_id_for(experiment: str, name: str, fold: int | str | FoldSpec, seed: int, inner_val_fold: int = 0) -> str:
    """``<experiment>_<name>_<part>_s<seed>`` with ``<part>`` from :meth:`FoldSpec.part`.

    ``inner_val_fold`` is the configured ``data.inner_val_fold`` (used for outer folds without an
    explicit ``_v<j>``): ``f03`` for ``j = 0``,
    ``f03_v<j>`` otherwise; ``hb`` and ``inner<k>`` do not depend on it.
    """
    run_id = f"{experiment}_{name}_{FoldSpec.parse(fold).part(inner_val_fold)}_s{int(seed)}"
    _validate_run_id(run_id)
    return run_id


def run_id_for_config(experiment: str, cfg: Mapping[str, Any], fold: int | str | FoldSpec) -> tuple[str, str]:
    """``(run_id, config_hash)`` that :func:`train_fold` uses for a resolved configuration."""
    eff, spec = apply_fold_spec(cfg, fold)
    rid = run_id_for(experiment, eff["name"], spec, int(eff["seed"]), int(eff["data"].get("inner_val_fold", 0)))
    return rid, config_hash(eff)


def model_regions(model_name: str, model_config: Mapping[str, Any]) -> tuple[str, ...]:
    """Anatomical regions a model reads from the batch."""
    cls = MODEL_CONFIG_CLASSES[model_name]
    cfg = cls.from_mapping({k: v for k, v in model_config.items() if k in {f.name for f in fields(cls)}})
    return tuple(cfg.regions)


def evaluation_grid(eval_cfg: Mapping[str, Any]) -> np.ndarray:
    """Shared evaluation grid: ``start, start + step, ... <= max`` plus the forced horizons."""
    start, step, stop = (float(eval_cfg[k]) for k in ("grid_start_days", "grid_step_days", "grid_max_days"))
    if step <= 0 or stop < start:
        raise ValueError("invalid evaluation grid settings")
    grid = np.arange(start, stop + 1e-9, step)
    forced = [float(f) for f in eval_cfg.get("forced_days", []) if start <= float(f) <= stop]
    return np.unique(np.round(np.concatenate([grid, forced]), 4))


#: ``fold`` value written to prediction tables of honest-broker runs.
HB_FOLD = -1


def surv_column(t: float) -> str:
    """Prediction-table column holding survival at day ``t`` (``surv_30``, ``surv_365.25``)."""
    return "surv_" + f"{float(t):.4f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- Breslow
@dataclass
class BreslowEstimator:
    """Breslow cumulative baseline hazard with delayed entry on the time-since-baseline scale.

    Fitted on training log-risks ``r``, landmarks ``entry`` and residual times; the residual
    survival of a patient with landmark ``L`` is ``exp(-(H0(L + u) - H0(L)) exp(r))``.
    """

    times: np.ndarray
    cumhaz: np.ndarray
    offset: float

    @classmethod
    def fit(cls, risk: np.ndarray, residual_time: np.ndarray, event: np.ndarray,
            entry: np.ndarray) -> "BreslowEstimator":
        r = np.asarray(risk, dtype=float)
        offset = float(np.mean(r)) if r.size else 0.0
        w = np.exp(np.clip(r - offset, -50, 50))
        stop = np.asarray(entry, dtype=float) + np.asarray(residual_time, dtype=float)
        start = np.asarray(entry, dtype=float)
        ev = np.asarray(event).astype(bool)
        times = np.unique(stop[ev])
        increments = np.zeros(times.size)
        for k, s in enumerate(times):
            at_risk = (start < s) & (stop >= s)
            denom = float(w[at_risk].sum())
            d = float(((stop == s) & ev).sum())
            increments[k] = d / denom if denom > 0 else 0.0
        return cls(times=times, cumhaz=np.cumsum(increments), offset=offset)

    def baseline(self, t: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.times, np.asarray(t, dtype=float), side="right") - 1
        padded = np.concatenate([[0.0], self.cumhaz])
        return padded[idx + 1]

    def survival(self, risk: np.ndarray, entry: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Residual survival [n, len(grid)] at days ``grid`` after each landmark."""
        r = np.exp(np.clip(np.asarray(risk, dtype=float) - self.offset, -50, 50))
        e = np.asarray(entry, dtype=float)
        h = self.baseline(e[:, None] + np.asarray(grid)[None, :]) - self.baseline(e)[:, None]
        return np.exp(-np.clip(h, 0.0, None) * r[:, None])

    def to_dict(self) -> dict[str, Any]:
        return {"times": self.times.tolist(), "cumhaz": self.cumhaz.tolist(), "offset": self.offset}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BreslowEstimator":
        return cls(times=np.asarray(d["times"], dtype=float), cumhaz=np.asarray(d["cumhaz"], dtype=float),
                   offset=float(d["offset"]))


# --------------------------------------------------------------------------- metrics
def survival_metrics(time_: np.ndarray, event: np.ndarray, risk: np.ndarray, surv: np.ndarray | None,
                     grid: np.ndarray, train_time: np.ndarray, train_event: np.ndarray,
                     auc_horizon: float = 365.25) -> dict[str, float]:
    """Uno's C, integrated Brier score and cumulative/dynamic AUC at ``auc_horizon``.

    IPCW weights use the reverse Kaplan--Meier censoring distribution of the training
    reference. The integrated Brier score is computed over grid points below the largest
    held-out follow-up time (and within the training follow-up); undefined metrics are NaN.
    """
    t = np.asarray(time_, dtype=float)
    e = np.asarray(event).astype(bool)
    out = {"cindex": float("nan"), "ibs": float("nan"), "auc_1y": float("nan"),
           "n": int(t.size), "events": int(e.sum())}
    if t.size == 0:
        return out
    cens = CensoringKM(train_time, train_event)
    if e.any():
        try:
            out["cindex"] = float(uno_cindex(t, e, np.asarray(risk, dtype=float), censoring=cens))
        except ValueError as exc:
            logger.debug("Uno C undefined: %s", exc)
    if surv is not None:
        keep = (grid < t.max()) & (grid <= float(np.max(train_time)))
        if keep.sum() >= 2:
            try:
                out["ibs"] = integrated_brier_score(t, e, surv[:, keep], grid[keep], censoring=cens)
            except ValueError as exc:
                logger.debug("IBS undefined: %s", exc)
    if auc_horizon < t.max():
        if surv is not None and np.any(np.isclose(grid, auc_horizon)):
            est = 1.0 - surv[:, int(np.argmin(np.abs(grid - auc_horizon)))]
        else:
            est = np.asarray(risk, dtype=float)
        try:
            _, auc = cumulative_dynamic_auc(t, e, est, [auc_horizon], censoring=cens)
            out["auc_1y"] = float(auc)
        except ValueError as exc:
            logger.debug("AUC undefined: %s", exc)
    return out


# --------------------------------------------------------------------------- helpers
def seed_everything(seed: int, deterministic: bool = False, cudnn_benchmark: bool = False) -> None:
    """Seed Python, NumPy and torch; configure cuDNN.

    cuDNN autotuning is off by default because crop batches change shape from batch to batch
    (observed visit-regions, lesion counts) and every new shape would trigger a new search.
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark) and not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _finite_or_none(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _clean(d: Mapping[str, Any]) -> dict[str, Any]:
    """Replace non-finite floats by ``None`` (valid JSON)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, Mapping):
            out[k] = _clean(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = _finite_or_none(v)
        else:
            out[k] = v
    return out


def read_meta(run_dir: Path) -> dict[str, Any] | None:
    """``meta.json`` of a run directory, or ``None``."""
    path = run_dir / "meta.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and "embedding" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float):
    """Learning-rate multiplier: linear warm-up then cosine decay to ``min_ratio``."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return factor


def empirical_hazards(interval: np.ndarray, event: np.ndarray, n_intervals: int) -> torch.Tensor:
    """Per-interval empirical hazards (events / patients entering the interval)."""
    k = np.asarray(interval, dtype=int)
    e = np.asarray(event, dtype=float)
    at_risk = np.array([(k >= j).sum() for j in range(n_intervals)], dtype=float)
    deaths = np.array([((k == j) & (e > 0)).sum() for j in range(n_intervals)], dtype=float)
    h = np.where(at_risk > 0, (deaths + 0.5) / (at_risk + 1.0), 0.5)
    return torch.as_tensor(h, dtype=torch.float32)


class _RunLock:
    """Exclusive, nonblocking advisory lock for one run on Windows and POSIX."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None

    def __enter__(self) -> "_RunLock":
        self._fh = self.path.open("a+b")
        self._fh.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._fh.close()
            raise RuntimeError(f"Cannot lock run {self.path.name[1:-5]}. Is it already running?") from exc
        return self

    def __exit__(self, *exc: Any) -> None:
        # Closing the descriptor releases its file lock on both platforms.
        self._fh.close()


class _RunLogHandler:
    """Attaches a file handler for the run log to the package logger."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handler = logging.FileHandler(path, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        self.handler.setLevel(logging.INFO)
        self.root = logging.getLogger("lmdsurv")
        self._old_level = self.root.level

    def __enter__(self) -> "_RunLogHandler":
        self.root.addHandler(self.handler)
        if self.root.level == logging.NOTSET or self.root.level > logging.INFO:
            self.root.setLevel(logging.INFO)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.root.removeHandler(self.handler)
        self.root.setLevel(self._old_level)
        self.handler.close()


# --------------------------------------------------------------------------- prediction
@dataclass
class Predictions:
    """Model outputs for one dataset in dataset row order."""

    risk: np.ndarray
    surv_k: np.ndarray | None
    loss: float
    terms: dict[str, float]


@dataclass(frozen=True)
class TestTimeAugmentation:
    """Test-time augmentation of predictions (the optional ``eval.tta_*`` settings).

    With ``passes = n > 1`` every prediction (validation metrics during training, the Breslow fit and
    the final prediction tables) averages ``n`` forward passes: the unaugmented input and ``n - 1``
    augmented copies. Each augmented copy shifts every visit-region crop (and every lesion-instance
    crop) by a random translation of at most ``max_translation_vox`` voxels per axis -- applied
    identically to PET, CT and mask, without rotation -- and multiplies the PET of each visit by a
    calibration factor drawn uniformly from ``1 +- pet_jitter`` (shared by the regions of a visit).
    No flip is applied (in particular never along the left-right axis, which would exchange the
    ipsilateral and contralateral lung). Survival curves are averaged as probabilities and risk
    scores as values; the objective is evaluated on the unaugmented pass only. The augmentation
    stream is seeded with ``seed`` at every prediction call, so predictions are reproducible.
    ``passes`` 0 or 1 (default 0) disables the augmentation.
    """

    __test__ = False  # not a pytest test class

    passes: int = OPTIONAL_EVAL_SETTINGS["tta_passes"]
    max_translation_vox: float = OPTIONAL_EVAL_SETTINGS["tta_max_translation_vox"]
    pet_jitter: float = OPTIONAL_EVAL_SETTINGS["tta_pet_jitter"]
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.passes, bool) or int(self.passes) != self.passes or self.passes < 0:
            raise ValueError("eval.tta_passes must be a non-negative integer")
        if not (math.isfinite(self.max_translation_vox) and self.max_translation_vox >= 0):
            raise ValueError("eval.tta_max_translation_vox must be a non-negative number")
        if not 0.0 <= self.pet_jitter < 0.5:
            raise ValueError("eval.tta_pet_jitter must be in [0, 0.5)")

    @classmethod
    def from_eval_config(cls, ecfg: Mapping[str, Any], seed: int = 0) -> "TestTimeAugmentation":
        """Settings of a resolved ``eval`` section (optional keys take their defaults)."""
        passes = ecfg.get("tta_passes", OPTIONAL_EVAL_SETTINGS["tta_passes"])
        if isinstance(passes, bool) or not isinstance(passes, (int, float, np.integer)) or passes != int(passes):
            raise ValueError("eval.tta_passes must be a non-negative integer")
        return cls(passes=int(passes),
                   max_translation_vox=float(ecfg.get("tta_max_translation_vox",
                                                      OPTIONAL_EVAL_SETTINGS["tta_max_translation_vox"])),
                   pet_jitter=float(ecfg.get("tta_pet_jitter", OPTIONAL_EVAL_SETTINGS["tta_pet_jitter"])),
                   seed=int(seed))

    @property
    def enabled(self) -> bool:
        """Whether more than one pass is averaged."""
        return self.passes > 1

    def augment_config(self) -> AugmentConfig:
        """Translation and PET-jitter augmentation of the extra passes."""
        return AugmentConfig(enabled=True, p_spatial=1.0, max_rotation_deg=0.0,
                             max_translation_vox=self.max_translation_vox, flip_prob=0.0, flip_axes=(),
                             p_noise=0.0, pet_noise_rel=0.0, ct_noise_hu=0.0, pet_jitter=self.pet_jitter)

    def augmenter(self) -> GPUAugmenter:
        """A freshly seeded augmenter (one per prediction call)."""
        return GPUAugmenter(self.augment_config(), seed=self.seed)

    def to_dict(self) -> dict[str, Any]:
        """Settings as recorded in ``meta.json["tta"]``."""
        return {"passes": self.passes, "max_translation_vox": self.max_translation_vox,
                "pet_jitter": self.pet_jitter, "seed": self.seed, "flips": "none"}


@dataclass
class HorizonTargets:
    """Fixed-horizon targets of one dataset for :func:`lmdsurv.models.losses.horizon_bce`.

    ``status`` [n, H] is 1 for patients who died by horizon ``u_h`` and 0 otherwise; ``weight``
    [n, H] holds the inverse-probability-of-censoring weights (0 for patients censored before
    ``u_h``); ``interp`` [H, K + 1] linearly interpolates survival at ``u_h`` from the cut points.
    """

    horizons: np.ndarray
    status: np.ndarray
    weight: np.ndarray
    interp: np.ndarray

    def attach(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Copy of ``batch`` with ``horizon_status``, ``horizon_weight`` and ``horizon_interp``
        (rows selected by ``batch["index"]``)."""
        index = batch["index"]
        rows = index.long().cpu().numpy()
        device = index.device
        out = dict(batch)
        out["horizon_status"] = torch.as_tensor(self.status[rows], device=device)
        out["horizon_weight"] = torch.as_tensor(self.weight[rows], device=device)
        out["horizon_interp"] = torch.as_tensor(self.interp, device=device).expand(len(rows), -1, -1)
        return out


def horizon_targets(time: np.ndarray, event: np.ndarray, cuts: np.ndarray, horizons: Sequence[float],
                    reference_time: np.ndarray, reference_event: np.ndarray) -> HorizonTargets:
    """Observed status and IPCW weights at fixed horizons.

    Weights follow :func:`lmdsurv.survival.discrete.ipcw_training_weights` (scheme ``"horizon"``)
    with the censoring distribution ``G`` estimated by reverse Kaplan--Meier on the training fold
    (``reference_time`` / ``reference_event``): ``1 / G(T_i-)`` for deaths by ``u``, ``1 / G(u)`` for
    patients followed beyond ``u`` and 0 for patients censored before ``u`` (raw weights capped at 20).
    Horizons outside ``(0, cuts[-1])`` are dropped with a warning.

    Raises:
        ValueError: when no horizon lies inside the interval grid.
    """
    c = np.asarray(cuts, dtype=float)
    hs = [float(u) for u in horizons]
    kept = [u for u in hs if 0.0 < u < c[-1]]
    if len(kept) < len(hs):
        logger.warning("loss.horizon_days %s outside the interval grid (0, %.1f] are ignored",
                       sorted(set(hs) - set(kept)), c[-1])
    if not kept:
        raise ValueError(f"no loss.horizon_days inside the interval grid (0, {c[-1]:.1f})")
    t = np.asarray(time, dtype=float)
    e = np.asarray(event).astype(bool)
    status = np.stack([(e & (t <= u)).astype(np.float32) for u in kept], axis=1)
    weight = np.stack([ipcw_training_weights(t, e, horizon=u, scheme="horizon", reference_time=reference_time,
                                             reference_event=reference_event, normalize=False)
                       for u in kept], axis=1).astype(np.float32)
    interp = interpolate_survival(np.eye(c.size), c, np.asarray(kept), method="linear").T.astype(np.float32)
    return HorizonTargets(horizons=np.asarray(kept), status=status, weight=weight, interp=interp)


def fit_biomarker_skip(model: nn.Module, loader: DataLoader, stats: Any, device: torch.device) -> dict[str, Any]:
    """Fit the training-fold statistics of the linear biomarker path of LMD-Surv.

    ``loader`` iterates over the training patients (unshuffled, without augmentation); ``stats`` is
    their :class:`lmdsurv.datasets.FoldStatistics`. Returns the summary recorded as
    ``meta.json["biomarker_skip"]``.
    """
    from ..models.lmdsurv import SKIP_REGION

    if SKIP_REGION not in stats.q_mean:
        raise ValueError(f"model_config.biomarker_skip needs the {SKIP_REGION!r} biomarker statistics")
    raw = model.fit_biomarker_skip(stats.q_mean[SKIP_REGION], stats.q_sd[SKIP_REGION],
                                   (prepare_batch(batch, device) for batch in loader))
    names = model.biomarker_feature_names()
    absent = raw[:, names.index("burden_absent_post")]
    summary = {"n_features": len(names), "features": names, "n_train": int(raw.shape[0]),
               "burden_absent_post_fraction": float(absent.mean()),
               "n_parameters": int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("skip_")))}
    logger.info("biomarker path: %d features from %d training patients (absent post-treatment burden %.0f%%), "
                "%d parameters", summary["n_features"], summary["n_train"],
                100 * summary["burden_absent_post_fraction"], summary["n_parameters"])
    return summary


def _select_risk(outputs: Mapping[str, torch.Tensor], objective: str, loss_cfg: LossConfig,
                 source: str) -> torch.Tensor:
    if source == "cumhaz" or (source == "auto" and objective == "discrete_time" and loss_cfg.lambda_cox <= 0):
        if "hazard_logits" in outputs:
            return cumulative_hazard_risk(outputs["hazard_logits"])
    if source == "cox" and "risk" not in outputs:
        raise KeyError("eval.risk_source='cox' but the model has no Cox head")
    return risk_from_outputs(outputs)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None,
            loss_cfg: LossConfig, risk_source: str = "auto", compute_loss: bool = True, *,
            batch_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
            tta: TestTimeAugmentation | None = None) -> Predictions:
    """Risk scores, interval-grid survival and the (batch-averaged) objective for a loader.

    ``batch_hook`` transforms every prepared batch (e.g. :meth:`HorizonTargets.attach`); ``tta``
    averages test-time-augmented passes (:class:`TestTimeAugmentation`; the objective uses the
    unaugmented pass).
    """
    model.eval()
    augmenter = tta.augmenter() if tta is not None and tta.enabled else None
    n = len(loader.dataset)
    risk = np.zeros(n)
    surv_k: np.ndarray | None = None
    total, weight = 0.0, 0
    terms: dict[str, float] = {}
    for batch in loader:
        batch = prepare_batch(batch, device)
        if batch_hook is not None:
            batch = batch_hook(batch)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                            enabled=amp_dtype is not None):
            outputs = model(batch)
        idx = batch["index"].cpu().numpy()
        r = _select_risk(outputs, model.objective, loss_cfg, risk_source).float()
        s = survival_from_outputs(outputs)
        if augmenter is not None:
            regions = tuple(reg for reg in REGIONS if f"{reg}/pet" in batch)
            r = r.clone()
            s = s.float().clone() if s is not None else None
            for _ in range(tta.passes - 1):  # type: ignore[union-attr]
                with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                    enabled=amp_dtype is not None):
                    out_p = model(augmenter(batch, regions))
                r += _select_risk(out_p, model.objective, loss_cfg, risk_source).float()
                if s is not None:
                    s += survival_from_outputs(out_p).float()
            r = r / tta.passes  # type: ignore[union-attr]
            s = s / tta.passes if s is not None else None  # type: ignore[union-attr]
        risk[idx] = r.cpu().numpy()
        if s is not None:
            if surv_k is None:
                surv_k = np.ones((n, s.shape[-1]))
            surv_k[idx] = s.float().cpu().numpy()
        if compute_loss:
            res = compute_objective(outputs, batch, model.objective, loss_cfg, model)
            b = len(idx)
            total += float(res.total.detach()) * b
            weight += b
            for k, v in res.terms.items():
                terms[k] = terms.get(k, 0.0) + v * b
    loss = total / weight if weight else float("nan")
    return Predictions(risk=risk, surv_k=surv_k, loss=loss,
                       terms={k: v / weight for k, v in terms.items()} if weight else {})


def survival_on_grid(pred: Predictions, cuts: np.ndarray, grid: np.ndarray, entry: np.ndarray,
                     breslow: BreslowEstimator | None, prefer_breslow: bool = False) -> np.ndarray | None:
    """Survival [n, len(grid)] on the evaluation grid (``None`` when unavailable).

    The interval-grid curve of the model is used when available, unless ``prefer_breslow`` is
    set (Cox-head-only training), in which case the Breslow baseline of the risk score is used.
    """
    if prefer_breslow and breslow is not None:
        return breslow.survival(pred.risk, entry, grid)
    if pred.surv_k is not None:
        return np.clip(interpolate_survival(pred.surv_k, cuts, grid, method="linear"), 0.0, 1.0)
    if breslow is not None:
        return breslow.survival(pred.risk, entry, grid)
    return None


def prediction_table(ds: LandmarkDataset, pred: Predictions, surv: np.ndarray | None, grid: np.ndarray,
                     fold: int | str, seed: int, name: str, role: str | None = None) -> pd.DataFrame:
    """Prediction table with the columns documented in the project design.

    ``fold`` is the outer fold index, or ``-1`` (:data:`HB_FOLD`) for runs trained on the
    'final' inner split (``"hb"`` dataset fold). ``role`` labels the rows (default: the
    dataset role).
    """
    df = pd.DataFrame({
        "patient_id": ds.patient_ids,
        "partition": ds.partition,
        "fold": HB_FOLD if fold == "hb" else int(fold),
        "role": role or ds.role,
        "seed": int(seed),
        "model": name,
        "time": ds.time,
        "event": ds.event.astype(int),
        "entry": ds.entry,
        "dt": ds.dt,
        "risk": pred.risk,
    })
    surv_cols = {surv_column(t): (surv[:, j] if surv is not None else np.nan) for j, t in enumerate(grid)}
    return pd.concat([df, pd.DataFrame(surv_cols, index=df.index)], axis=1)


# --------------------------------------------------------------------------- training
def _seed_worker(worker_id: int, *, seed: int) -> None:
    np.random.seed((seed + worker_id) % (2 ** 32))


def _make_loader(ds: LandmarkDataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device,
                 seed: int, drop_last: bool = False) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, collate_fn=collate_samples,
                      num_workers=num_workers, pin_memory=device.type == "cuda", generator=gen,
                      persistent_workers=num_workers > 0,
                      worker_init_fn=partial(_seed_worker, seed=seed) if num_workers > 0 else None)


def build_run_model(cfg: Mapping[str, Any], train_ds: LandmarkDataset) -> tuple[nn.Module, dict[str, Any]]:
    """Build the configured model with data-derived sizes (intervals, ``q``, aux and clinical dimensions)."""
    name = cfg["model"]
    cls = MODEL_CONFIG_CLASSES[name]
    names = {f.name for f in fields(cls)}
    model_cfg = dict(cfg.get("model_config") or {})
    derived = {"n_intervals": train_ds.stats.n_intervals, "q_dim": getattr(train_ds, "q_dim", Q_DIM),
               "aux_dim": train_ds.aux_dim, "n_clinical": getattr(train_ds, "n_clinical", None)}
    derived = {k: v for k, v in derived.items() if v is not None}
    for key, value in derived.items():
        if key in names:
            if key in model_cfg and model_cfg[key] != value:
                logger.info("model_config.%s=%s replaced by the data-derived value %s", key, model_cfg[key], value)
            model_cfg[key] = value
    model = build_model(name, {k: v for k, v in model_cfg.items() if k in names})
    resolved = model.config.to_dict() if hasattr(model.config, "to_dict") else asdict(model.config)
    return model, resolved


def train_fold(config: Mapping[str, Any], fold: int | str, seed: int | None = None,
               device: str | torch.device = "cuda", *, experiment: str = "bench", paths: Paths | None = None,
               force: bool = False, run_id: str | None = None) -> dict[str, Any]:
    """Train and evaluate one configuration on one fold; return the final ``meta.json`` content.

    Args:
        config: run configuration (merged over :data:`DEFAULT_CONFIG`).
        fold: fold specification: outer fold index, ``"f<kk>_v<j>"``,
            ``"hb"`` (train on the development partition with an inner validation split, predict
            the honest-broker partition once) or ``"inner<k>"``.
        seed: training seed (defaults to ``config["seed"]``).
        device: torch device; CUDA devices enable bf16 autocast when ``train.amp == "bf16"``.
        experiment: experiment label (first component of the run identifier).
        paths: workspace paths (default :func:`lmdsurv.config.get_paths`).
        force: back up an existing run directory, then train from scratch.
        run_id: explicit run identifier (default :func:`run_id_for`).
    """
    paths = paths or get_paths()
    cfg = resolve_config(config)
    if seed is not None:
        cfg["seed"] = int(seed)
    seed = int(cfg["seed"])
    cfg, spec = apply_fold_spec(cfg, fold)
    inner_val_fold = int(cfg["data"].get("inner_val_fold", 0))
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")
    run_id = run_id or run_id_for(experiment, cfg["name"], spec, seed, inner_val_fold)
    _validate_run_id(run_id)
    run_dir = paths.runs / run_id
    if run_dir.resolve() != paths.runs.resolve() / run_id:
        raise ValueError("The run directory must be a direct, non-linked child of the runs directory.")
    chash = config_hash(cfg)
    meta_old = read_meta(run_dir)
    if meta_old is not None and not force:
        if meta_old.get("state") == "done":
            if meta_old.get("config_hash") == chash:
                logger.info("%s already finished; skipping (use force to retrain)", run_id)
                return meta_old
            raise RuntimeError(f"{run_id} finished with a different configuration "
                               f"({meta_old.get('config_hash')} != {chash}); rerun with force")
    paths.runs.mkdir(parents=True, exist_ok=True)
    with _RunLock(paths.runs / f".{run_id}.lock"), _RunLogHandler(paths.logs / f"{run_id}.log"):
        if force and run_dir.exists():
            backup = paths.runs / f".{run_id}.backup-{time.time_ns()}"
            run_dir.rename(backup)
            logger.info("Previous run moved to %s", backup)
            meta_old = None
        run_dir.mkdir(parents=True, exist_ok=True)
        predict_test = bool(cfg["eval"].get("predict_test", True))
        meta: dict[str, Any] = {
            "run_id": run_id, "model": cfg["model"], "name": cfg["name"], "variant": cfg.get("variant"),
            "experiment": experiment,
            "fold": spec.meta_fold(inner_val_fold), "fold_spec": spec.part(inner_val_fold),
            "outer_fold": spec.index if spec.kind == "outer" else None, "inner_val_fold": inner_val_fold,
            "test_partition": (None if not predict_test else
                               "honest_broker" if spec.tests_honest_broker else "development"),
            "seed": seed, "state": "running", "started": time.time(), "updated": time.time(),
            "config": cfg, "config_hash": chash, "gpu": device.index if device.type == "cuda" else None,
            "device": str(device), "pid": os.getpid(), "best": None,
        }
        if meta_old is not None and meta_old.get("config_hash") == chash:
            meta["started"] = meta_old.get("started", meta["started"])
        _atomic_json(run_dir / "meta.json", meta)
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        try:
            return _train(cfg, spec, seed, device, run_dir, meta, paths)
        except BaseException as exc:
            meta.update(state="failed", updated=time.time(), error=f"{type(exc).__name__}: {exc}")
            _atomic_json(run_dir / "meta.json", _clean(meta))
            logger.error("%s failed:\n%s", run_id, traceback.format_exc())
            raise


def _train(cfg: dict[str, Any], spec: FoldSpec, seed: int, device: torch.device, run_dir: Path,
           meta: dict[str, Any], paths: Paths) -> dict[str, Any]:
    tcfg, ecfg = cfg["train"], cfg["eval"]
    seed_everything(seed, bool(tcfg["deterministic"]), bool(tcfg["cudnn_benchmark"]))
    fold = spec.dataset_fold
    predict_test = bool(ecfg.get("predict_test", True))
    val_role, test_role = ("inner_val", "hb") if spec.kind == "inner" else ("val", "test")
    logger.info("run %s: model %s (%s), fold %s, seed %d, device %s", meta["run_id"], cfg["model"], cfg["name"],
                meta["fold_spec"], seed, device)

    # ---------------------------------------------------------------- data
    data_map = without_settings(cfg["data"], BASELINE_AUX_DATA_SETTINGS)
    data_map["regions"] = list(model_regions(cfg["model"], cfg.get("model_config") or {}))
    data_cfg = DataConfig.from_mapping(data_map)
    cohort = load_cohort(paths, data_cfg)
    splits_path = Path(data_cfg.splits_path) if data_cfg.splits_path else paths.derived / "splits.json"
    splits = make_or_load_splits(cohort, path=splits_path, seed=data_cfg.split_seed,
                                 n_outer=data_cfg.n_outer, n_inner=data_cfg.n_inner)
    store = CropStore(paths, data_cfg, FeatureTables.load(paths, data_cfg))
    train_ds = LandmarkDataset(cohort, splits, fold, "train", data_cfg, store=store, paths=paths)
    val_ds = LandmarkDataset(cohort, splits, fold, "val", data_cfg, stats=train_ds.stats, store=store, paths=paths)
    test_ds = (LandmarkDataset(cohort, splits, fold, "test", data_cfg, stats=train_ds.stats, store=store,
                               paths=paths) if predict_test else None)
    for ds in (val_ds, test_ds):
        if ds is not None:
            ds.preload()
    loss_cfg = LossConfig.from_mapping(without_settings(cfg["loss"], BASELINE_AUX_LOSS_SETTINGS))
    baseline_aux = BaselineAuxiliary.for_run(cfg, data_cfg, cohort, splits, fold, train_ds, val_ds, paths, seed)
    if loss_cfg.ipcw:
        train_ds.set_ipcw_weights(tcfg.get("ipcw_horizon"))
    nw = int(data_cfg.num_workers)
    bs = int(tcfg["batch_size"])
    train_loader = _make_loader(train_ds, bs, True, nw, device, seed, drop_last=len(train_ds) > bs)
    eval_bs = int(tcfg["eval_batch_size"])
    nw_eval = min(nw, 2)
    train_eval_loader = _make_loader(train_ds, eval_bs, False, nw_eval, device, seed)
    val_loader = _make_loader(val_ds, eval_bs, False, nw_eval, device, seed)
    test_loader = _make_loader(test_ds, eval_bs, False, nw_eval, device, seed) if test_ds is not None else None
    grid = evaluation_grid(ecfg)
    cuts = np.asarray(train_ds.stats.cuts)
    log_test = bool(ecfg["log_test_curves"]) and not spec.tests_honest_broker and test_ds is not None

    # ---------------------------------------------------------------- model
    model, model_cfg = build_run_model(cfg if baseline_aux is None else baseline_aux.model_run_config(cfg), train_ds)
    # Cox-head-only training of a discrete-time model: survival from a Breslow baseline of the Cox risk.
    use_breslow = loss_cfg.lambda_dt <= 0
    if use_breslow and (getattr(model, "cox_head", None) is None or loss_cfg.lambda_cox <= 0):
        raise ValueError("loss.lambda_dt = 0 requires a model with a Cox head and loss.lambda_cox > 0")
    model.to(device)
    if hasattr(model, "fit_time_embedding"):
        model.fit_time_embedding(train_ds.dt)
    hazard_head = getattr(model, "hazard_head", None)
    if tcfg["init_baseline"] and hazard_head is not None and hasattr(hazard_head, "init_baseline"):
        hazard_head.init_baseline(empirical_hazards(train_ds.interval, train_ds.event,
                                                    train_ds.stats.n_intervals).to(device))
    if baseline_aux is not None:
        baseline_aux.init_head(model, bool(tcfg["init_baseline"]))
        meta["baseline_aux"] = baseline_aux.summary()
    if getattr(model, "uses_biomarker_skip", False):
        meta["biomarker_skip"] = fit_biomarker_skip(model, train_eval_loader, train_ds.stats, device)
    horizon_hooks: dict[str, Callable[[dict[str, Any]], dict[str, Any]] | None] = {
        "train": None, "val": None, "test": None}
    if loss_cfg.lambda_horizon > 0:
        for role, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            if ds is not None:
                horizon_hooks[role] = horizon_targets(ds.time, ds.event, cuts, loss_cfg.horizon_days,
                                                      train_ds.time, train_ds.event).attach
        meta["horizon_loss"] = {"lambda_horizon": loss_cfg.lambda_horizon,
                                "horizon_days": [float(u) for u in loss_cfg.horizon_days]}
    tta = TestTimeAugmentation.from_eval_config(ecfg, seed)
    if tta.enabled:
        meta["tta"] = tta.to_dict()
    n_params = count_parameters(model)
    n_test = len(test_ds) if test_ds is not None else 0
    meta.update(n_params=n_params, model_config=model_cfg, n_intervals=train_ds.stats.n_intervals,
                cuts=train_ds.stats.cuts, n_train=len(train_ds), n_val=len(val_ds), n_test=n_test,
                regions=list(data_cfg.regions), survival_source="breslow" if use_breslow else "model")
    logger.info("%s: %d trainable parameters; train/val/test %d/%d/%d", cfg["model"], n_params,
                len(train_ds), len(val_ds), n_test)
    amp_dtype = torch.bfloat16 if (tcfg["amp"] == "bf16" and device.type == "cuda") else None
    optimizer = torch.optim.AdamW(_param_groups(model, float(tcfg["weight_decay"])), lr=float(tcfg["lr"]),
                                  betas=tuple(tcfg["betas"]))
    steps_per_epoch = max(1, len(train_loader))
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(epochs * steps_per_epoch, int(tcfg["warmup_epochs"]) * steps_per_epoch,
                                 float(tcfg["min_lr_ratio"])))
    ct_scale = {r: train_ds.stats.ct_sd["lung" if r in ("lung_ipsi", "lung_contra") else "soft"]
                for r in data_cfg.regions}
    augmenter = GPUAugmenter(tcfg["augment"], ct_scale_hu=ct_scale, seed=seed)
    regions = tuple(r for r in REGIONS if r in data_cfg.regions)
    stopper = EarlyStopping.from_train_config(tcfg)
    monitor = stopper.monitor
    meta["early_stopping"] = stopper.to_dict()

    # ---------------------------------------------------------------- resume
    start_epoch, best, bad_epochs = 1, None, 0
    best_state: dict[str, torch.Tensor] | None = None
    epoch_times: list[float] = []
    last_path = run_dir / "last.pt"
    metrics_path = run_dir / "metrics.jsonl"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state.get("config_hash") == meta["config_hash"]:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            augmenter.load_state_dict(state.get("augmenter", {}))
            train_loader.generator.set_state(state["loader_generator"])
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            start_epoch = int(state["epoch"]) + 1
            best, bad_epochs = state["best"], int(state["bad_epochs"])
            best_state = state["best_state"]
            epoch_times = list(state.get("epoch_times", []))
            logger.info("resuming %s after epoch %d", meta["run_id"], start_epoch - 1)
        else:
            logger.warning("ignoring %s written for a different configuration", last_path)
            last_path.unlink()
    _truncate_metrics(metrics_path, start_epoch - 1)

    # ---------------------------------------------------------------- epochs
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    nonfinite = 0
    breslow: BreslowEstimator | None = None
    for epoch in range(start_epoch, epochs + 1):
        if stopper.should_stop(epoch, best, bad_epochs):
            break
        t0 = time.time()
        model.train()
        sums: dict[str, float] = {}
        n_seen = 0
        if baseline_aux is not None:
            baseline_aux.start_epoch(epoch)
        for batch in train_loader:
            batch = prepare_batch(batch, device)
            if horizon_hooks["train"] is not None:
                batch = horizon_hooks["train"](batch)
            batch = augmenter(batch, regions)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                enabled=amp_dtype is not None):
                outputs = model(batch)
            res = compute_objective(outputs, batch, model.objective, loss_cfg, model)
            if baseline_aux is not None:
                res = baseline_aux.add_loss(res, model, device, amp_dtype, augmenter, regions)
            if not torch.isfinite(res.total):
                nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                logger.warning("epoch %d: non-finite loss skipped (%d so far)", epoch, nonfinite)
                if nonfinite > int(tcfg["max_nonfinite_steps"]):
                    raise FloatingPointError("too many non-finite training losses")
                continue
            optimizer.zero_grad(set_to_none=True)
            res.total.backward()
            if float(tcfg["grad_clip"]) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            optimizer.step()
            scheduler.step()
            b = int(batch["dt"].shape[0])
            n_seen += b
            sums["loss"] = sums.get("loss", 0.0) + float(res.total.detach()) * b
            for k, v in res.terms.items():
                sums[k] = sums.get(k, 0.0) + v * b
        train_stats = {k: v / max(n_seen, 1) for k, v in sums.items()}
        t_train = time.time() - t0

        if use_breslow:
            tr_pred = predict(model, train_eval_loader, device, amp_dtype, loss_cfg, ecfg["risk_source"], False,
                              tta=tta)
            breslow = BreslowEstimator.fit(tr_pred.risk, train_ds.time, train_ds.event, train_ds.entry)
        record: dict[str, Any] = {"epoch": epoch, "train_loss": train_stats.get("loss", float("nan"))}
        record.update({f"train_{k}": v for k, v in train_stats.items() if k != "loss"})
        evals = [("val", val_ds, val_loader)] + ([("test", test_ds, test_loader)] if log_test else [])
        for role, ds, loader in evals:
            pred = predict(model, loader, device, amp_dtype, loss_cfg, ecfg["risk_source"],
                           batch_hook=horizon_hooks[role], tta=tta)
            surv = survival_on_grid(pred, cuts, grid, ds.entry, breslow, prefer_breslow=use_breslow)
            m = survival_metrics(ds.time, ds.event, pred.risk, surv, grid, train_ds.time, train_ds.event,
                                 float(ecfg["auc_horizon_days"]))
            record.update({f"{role}_loss": pred.loss, f"{role}_cindex": m["cindex"], f"{role}_ibs": m["ibs"],
                           f"{role}_auc_1y": m["auc_1y"]})
        if monitor in COMPOSITE_MONITORS:
            record[monitor] = stopper.value(record)
        record["lr"] = float(optimizer.param_groups[0]["lr"])
        epoch_times.append(time.time() - t0)
        record["epoch_seconds"] = epoch_times[-1]
        record["train_seconds"] = t_train
        record.update(gpu_memory_mb(device))
        record["ts"] = time.time()

        value = stopper.value(record)
        improved = False
        if stopper.eligible(epoch):
            improved = stopper.improves(value, best)
            if improved:
                best = {"epoch": epoch, "value": value if math.isfinite(value) else None, "monitor": monitor,
                        "val_ibs": record.get("val_ibs"), "val_cindex": record.get("val_cindex"),
                        "val_loss": record.get("val_loss"), "val_auc_1y": record.get("val_auc_1y")}
                if monitor in COMPOSITE_MONITORS:
                    best[monitor] = record[monitor]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_clean(record)) + "\n")
        logger.info("epoch %3d  train %.4f  val loss %.4f  C %.3f  IBS %.4f  AUC1y %.3f  lr %.2e  %.1fs%s",
                    epoch, record["train_loss"], record.get("val_loss", float("nan")),
                    record.get("val_cindex", float("nan")), record.get("val_ibs", float("nan")),
                    record.get("val_auc_1y", float("nan")), record["lr"], epoch_times[-1],
                    "  *" if improved else "")
        meta.update(updated=time.time(), epoch=epoch, epochs=epochs, best=_clean(best or {}),
                    seconds_per_epoch=float(np.mean(epoch_times)), **gpu_memory_mb(device))
        _atomic_json(run_dir / "meta.json", _clean(meta))
        torch.save({
            "epoch": epoch, "config_hash": meta["config_hash"], "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "augmenter": augmenter.state_dict(), "loader_generator": train_loader.generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "best": best, "bad_epochs": bad_epochs, "best_state": best_state, "epoch_times": epoch_times,
        }, last_path.with_suffix(".tmp"))
        os.replace(last_path.with_suffix(".tmp"), last_path)

    # ---------------------------------------------------------------- final evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    if use_breslow:
        tr_pred = predict(model, train_eval_loader, device, amp_dtype, loss_cfg, ecfg["risk_source"], False,
                          tta=tta)
        breslow = BreslowEstimator.fit(tr_pred.risk, train_ds.time, train_ds.event, train_ds.entry)
    else:
        breslow = None
    final: dict[str, Any] = {"test": None}
    outputs = [("val", val_ds, val_loader, "val_predictions.parquet", val_role)]
    if test_ds is not None:
        outputs.append(("test", test_ds, test_loader, "predictions.parquet", test_role))
    for key, ds, loader, filename, role in outputs:
        pred = predict(model, loader, device, amp_dtype, loss_cfg, ecfg["risk_source"],
                       batch_hook=horizon_hooks[key], tta=tta)
        surv = survival_on_grid(pred, cuts, grid, ds.entry, breslow, prefer_breslow=use_breslow)
        final[key] = survival_metrics(ds.time, ds.event, pred.risk, surv, grid, train_ds.time, train_ds.event,
                                      float(ecfg["auc_horizon_days"]))
        final[key]["loss"] = pred.loss
        table = prediction_table(ds, pred, surv, grid, fold, seed, cfg["name"], role=role)
        tmp = run_dir / f".{filename}.tmp"
        table.to_parquet(tmp, index=False)
        os.replace(tmp, run_dir / filename)
    ckpt = {
        "run_id": meta["run_id"], "model": cfg["model"], "model_config": model_cfg, "model_state": model.state_dict(),
        "stats": train_ds.stats.to_dict(), "data_config": data_cfg.to_dict(), "eval_grid": grid.tolist(),
        "breslow": breslow.to_dict() if breslow is not None else None, "epoch": (best or {}).get("epoch"),
        "config": cfg, "config_hash": meta["config_hash"], "fold_spec": meta["fold_spec"],
        "inner_val_fold": meta["inner_val_fold"],
    }
    torch.save(ckpt, run_dir / "checkpoint.tmp")
    os.replace(run_dir / "checkpoint.tmp", run_dir / "checkpoint.pt")
    if last_path.exists():
        last_path.unlink()
    meta.update(state="done", updated=time.time(), finished=time.time(), val=final["val"], test=final["test"],
                epochs_run=len(epoch_times), seconds_per_epoch=float(np.mean(epoch_times)) if epoch_times else None,
                eval_grid=grid.tolist(), stopped_early=len(epoch_times) < epochs, **gpu_memory_mb(device))
    meta = _clean(meta)
    _atomic_json(run_dir / "meta.json", meta)
    shown = "test" if final["test"] is not None else "val"
    logger.info("%s done: best epoch %s; %s C %.3f IBS %.4f AUC1y %.3f (n=%d, events=%d)", meta["run_id"],
                (best or {}).get("epoch"), shown, final[shown]["cindex"], final[shown]["ibs"],
                final[shown]["auc_1y"], final[shown]["n"], final[shown]["events"])
    return meta


def gpu_memory_mb(device: torch.device) -> dict[str, float]:
    """Peak allocated and reserved CUDA memory of this process on ``device`` (MiB; empty on CPU)."""
    if device.type != "cuda":
        return {}
    return {"gpu_mem_peak_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
            "gpu_mem_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 2**20, 1)}


def _truncate_metrics(path: Path, last_epoch: int) -> None:
    """Keep only epochs ``<= last_epoch`` in ``metrics.jsonl`` (resume consistency)."""
    if not path.exists():
        return
    keep = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                if int(json.loads(line)["epoch"]) <= last_epoch:
                    keep.append(line)
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(keep)
    os.replace(tmp, path)


def load_trained_model(run_dir: Path | str, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the best model of a trusted LMD-Surv run and return its checkpoint.

    Checkpoints contain tensors and plain configuration data. Loading is restricted
    to weights-only deserialization, including for runs from previous versions.
    """
    ckpt = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not {"model", "model_config", "model_state"} <= ckpt.keys():
        raise ValueError("Expected an LMD-Surv training checkpoint with model settings and weights")
    model = build_model(ckpt["model"], ckpt["model_config"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


__all__ = [
    "BreslowEstimator", "COMPOSITE_MONITORS", "DEFAULT_CONFIG", "EarlyStopping", "FoldSpec", "HB_FOLD",
    "HorizonTargets", "MODEL_CONFIG_CLASSES", "MONITORS", "OPTIONAL_EVAL_SETTINGS",
    "OPTIONAL_TRAIN_SETTINGS", "TestTimeAugmentation", "fit_biomarker_skip", "horizon_targets", "Predictions",
    "apply_fold_spec", "build_run_model", "config_hash", "deep_merge", "empirical_hazards",
    "evaluation_grid", "load_trained_model", "model_regions", "normalise_fold", "predict",
    "prediction_table", "read_meta", "resolve_config", "run_id_for", "run_id_for_config",
    "survival_metrics", "survival_on_grid", "surv_column", "train_fold", "warmup_cosine",
]
