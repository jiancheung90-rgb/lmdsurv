"""Auxiliary supervision from pretreatment-only samples of the baseline-eligible cohort.

The landmark cohort requires scans at both visits. The auxiliary cohort also includes
eligible development patients who have only a pretreatment scan and survival follow-up.
When ``data.baseline_aux`` is enabled,
the trainer draws, at every optimisation step, one additional batch of *pretreatment-only*
samples (post-treatment visit unobserved) and adds

    ``loss.lambda_baseline_aux * L_DT(baseline_hazard_logits; interval_0, event_0)``

to the objective, where ``L_DT`` is the discrete-time likelihood of overall survival measured
from the pretreatment scan (``time = os_days - pre_day``, ``event = os_event``) on an interval
grid fitted to these auxiliary training times. ``baseline_hazard_logits`` comes from the separate
:class:`lmdsurv.models.heads.BaselineSurvivalHead` of LMD-Surv (``model_config.baseline_aux_head``),
so the landmark heads and their predictions are unchanged; the shared encoders and fusion layers
receive the additional gradient.

Auxiliary patients of a run (:func:`auxiliary_membership`): the baseline-eligible patients of
the run's training role plus the baseline-eligible development patients outside the primary
cohort. Validation-role patients, held-out (test-role) patients -- whether or not the run
predicts them -- and every honest-broker patient are excluded. Membership is checked and the
counts are logged and recorded as ``meta.json["baseline_aux"]``.

The packaged LMD-Surv configuration enables the loader and its dedicated head with a
loss weight of 0.3. The following defaults apply to custom configurations that omit them.

* ``data.baseline_aux`` (default false): enable the auxiliary loader;
* ``data.baseline_aux_batch_size`` (default: ``train.batch_size``): auxiliary batch size;
* ``loss.lambda_baseline_aux`` (default 0): weight of the auxiliary term (must be > 0 when on);
* ``model_config.baseline_aux_head`` (default false; required when on), ``baseline_aux_input``
  (``"pre_mean"`` or ``"pooled"``) and ``baseline_aux_hidden`` (see
  :class:`lmdsurv.models.LMDSurvConfig`); ``baseline_aux_intervals`` is set from the data.
"""
from __future__ import annotations

import copy
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import Paths, get_paths
from ..datasets import (
    LESION,
    CropStore,
    DataConfig,
    FoldStatistics,
    LandmarkDataset,
    case_of,
    fold_patient_ids,
    prepare_batch,
)
from ..models import collate_samples
from ..models.losses import LossOutput, discrete_time_nll
from ..survival.discrete import discretize, make_interval_grid
from ..survival.splits import DEVELOPMENT, HONEST_BROKER, Splits, normalize_partition

logger = logging.getLogger("lmdsurv.train.pretreatment")

#: ``data`` settings of the auxiliary loader and their defaults.
DATA_SETTINGS: dict[str, Any] = {"baseline_aux": False, "baseline_aux_batch_size": None}
#: ``loss`` settings of the auxiliary term and their defaults.
LOSS_SETTINGS: dict[str, Any] = {"lambda_baseline_aux": 0.0}
#: Batch keys of the auxiliary targets.
TARGET_KEYS = ("baseline_interval", "baseline_event", "baseline_time")
#: Landmark target keys removed from auxiliary samples (they do not describe the auxiliary task).
_LANDMARK_TARGETS = ("interval", "event", "time", "entry", "aux_target", "aux_mask", "ipcw_weight")
#: Columns of the cohort table that the auxiliary cohort needs.
REQUIRED_COLUMNS = ("patient_id", "baseline_eligible", "os_days", "os_event", "pre_day")


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class BaselineAuxSettings:
    """Resolved auxiliary-supervision settings of one run configuration."""

    enabled: bool = False
    batch_size: int | None = None
    weight: float = 0.0
    head: bool = False

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "BaselineAuxSettings":
        """Read and validate the settings of a (resolved) run configuration.

        Raises:
            ValueError: for inconsistent settings -- the option needs model ``lmdsurv`` with
                ``model_config.baseline_aux_head: true`` and ``loss.lambda_baseline_aux > 0``, and
                neither the head nor a positive weight may be set without ``data.baseline_aux``.
        """
        data = cfg.get("data") or {}
        loss = cfg.get("loss") or {}
        model_cfg = cfg.get("model_config") or {}
        enabled = data.get("baseline_aux", DATA_SETTINGS["baseline_aux"])
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("data.baseline_aux must be true or false")
        bs = data.get("baseline_aux_batch_size", DATA_SETTINGS["baseline_aux_batch_size"])
        if bs is not None and (isinstance(bs, bool) or not float(bs).is_integer() or int(bs) < 1):
            raise ValueError("data.baseline_aux_batch_size must be a positive integer")
        weight = loss.get("lambda_baseline_aux", LOSS_SETTINGS["lambda_baseline_aux"])
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) \
                or weight < 0:
            raise ValueError("loss.lambda_baseline_aux must be a non-negative number")
        head = bool(model_cfg.get("baseline_aux_head", False))
        if enabled:
            if str(cfg.get("model", "")).lower() != "lmdsurv":
                raise ValueError("data.baseline_aux is available for model 'lmdsurv' only")
            if not head:
                raise ValueError("data.baseline_aux requires model_config.baseline_aux_head: true")
            if weight <= 0:
                raise ValueError("data.baseline_aux requires loss.lambda_baseline_aux > 0")
        else:
            if head:
                raise ValueError("model_config.baseline_aux_head requires data.baseline_aux: true")
            if weight > 0:
                raise ValueError("loss.lambda_baseline_aux > 0 requires data.baseline_aux: true")
        return cls(enabled=bool(enabled), batch_size=None if bs is None else int(bs), weight=float(weight),
                   head=head)


def validate_baseline_aux_settings(cfg: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` for inconsistent auxiliary-supervision settings (see :class:`BaselineAuxSettings`)."""
    BaselineAuxSettings.from_config(cfg)


def without_settings(section: Mapping[str, Any] | None, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a configuration section without the auxiliary-supervision keys of ``settings``."""
    return {k: v for k, v in (section or {}).items() if k not in settings}


# --------------------------------------------------------------------------- cohort
def load_baseline_cohort(paths: Paths | None = None, config: DataConfig | Mapping | None = None) -> pd.DataFrame:
    """Baseline-eligible development patients with overall survival from the pretreatment scan.

    Reads the cohort table (``data.cohort_path``, default ``derived/cohort.parquet``) and keeps
    the rows with ``baseline_eligible`` true in the development partition. Honest-broker rows
    are dropped here and never reach a dataset. Returns one row per patient, sorted by
    ``patient_id``, with ``patient_id``, ``case``, ``partition`` (``development``), ``time``
    (``os_days - pre_day``), ``event`` (``os_event``), ``entry`` (``pre_day``, days from the
    patient base date), ``dt`` (scan interval or NaN) and ``primary`` (``primary_cohort`` flag,
    false when the table has none). Rows without a positive finite follow-up are excluded. The
    number of honest-broker rows dropped is stored as ``attrs["n_honest_broker_dropped"]``.

    Raises:
        FileNotFoundError: when the cohort table is absent.
        KeyError: when a column of :data:`REQUIRED_COLUMNS` or the partition is missing.
    """
    paths = paths or get_paths()
    cfg = config if isinstance(config, DataConfig) else DataConfig.from_mapping(config)
    path = Path(cfg.cohort_path) if cfg.cohort_path else paths.derived / "cohort.parquet"
    if not path.exists():
        raise FileNotFoundError(f"data.baseline_aux needs the cohort table {path}")
    raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"cohort table {path} lacks the columns {missing} needed by data.baseline_aux")
    if "partition" in raw.columns:
        partition = raw["partition"].map(normalize_partition)
    elif "honest_broker" in raw.columns:
        partition = raw["honest_broker"].astype(bool).map(normalize_partition)
    else:
        raise KeyError(f"cohort table {path} has no 'partition' or 'honest_broker' column")
    eligible = raw["baseline_eligible"].fillna(False).astype(bool).to_numpy()
    hb = (partition == HONEST_BROKER).to_numpy()
    keep = eligible & (partition == DEVELOPMENT).to_numpy()
    rows = raw[keep]
    os_days = pd.to_numeric(rows["os_days"], errors="coerce").to_numpy(dtype=float)
    pre_day = pd.to_numeric(rows["pre_day"], errors="coerce").to_numpy(dtype=float)
    dt_col = next((c for c in ("scan_interval_days", "interval_days") if c in rows.columns), None)
    df = pd.DataFrame({
        "patient_id": rows["patient_id"].astype(str).to_numpy(),
        "partition": DEVELOPMENT,
        "time": os_days - pre_day,
        "event": pd.to_numeric(rows["os_event"], errors="coerce").to_numpy(dtype=float),
        "entry": pre_day,
        "dt": (pd.to_numeric(rows[dt_col], errors="coerce").to_numpy(dtype=float) if dt_col
               else np.full(len(rows), np.nan)),
        "primary": (rows["primary_cohort"].fillna(False).astype(bool).to_numpy() if "primary_cohort" in rows.columns
                    else np.zeros(len(rows), dtype=bool)),
    })
    df["case"] = [case_of(p) for p in df["patient_id"]]
    ok = np.isfinite(df["time"]) & np.isfinite(df["event"]) & (df["time"] > 0)
    if (~ok).any():
        logger.info("baseline cohort: %d baseline-eligible development rows without follow-up excluded",
                    int((~ok).sum()))
    df = df[ok].copy()
    df["event"] = (df["event"] > 0).astype(int)
    if df["case"].duplicated().any():
        raise ValueError(f"duplicated patients in the baseline cohort of {path}")
    df = df.sort_values("patient_id", kind="mergesort").reset_index(drop=True)
    df.attrs["n_honest_broker_dropped"] = int((eligible & hb).sum())
    logger.info("baseline cohort from %s: %d baseline-eligible development patients (%d primary, %d events); "
                "%d baseline-eligible honest-broker rows dropped", path, len(df), int(df["primary"].sum()),
                int(df["event"].sum()), df.attrs["n_honest_broker_dropped"])
    return df


@dataclass(frozen=True)
class AuxiliaryMembership:
    """Auxiliary patients of one run and the counts recorded in ``meta.json``."""

    patient_ids: list[str]
    counts: dict[str, int]


def auxiliary_membership(baseline: pd.DataFrame, primary_ids: Sequence[str], train_ids: Sequence[str],
                         excluded_ids: Mapping[str, Sequence[str]],
                         honest_broker_cases: Sequence[int] = ()) -> AuxiliaryMembership:
    """Select the auxiliary patients of a run.

    Members are the baseline-cohort patients of the training role (``train_ids``) plus the
    baseline-cohort patients outside the primary cohort (``primary_ids``: every patient of the
    landmark cohort, both partitions). Patients are matched by trial case number.

    Args:
        baseline: :func:`load_baseline_cohort` table.
        primary_ids: patients of the landmark (primary) cohort.
        train_ids: training-role patients of the run.
        excluded_ids: role name -> patients that must not be used (validation, held-out test).
        honest_broker_cases: case numbers of honest-broker patients from independent sources.

    Raises:
        ValueError: when a member is an excluded or honest-broker patient, or not in the
            development partition.
    """
    base_cases = {int(c): str(p) for c, p in zip(baseline["case"], baseline["patient_id"])}
    primary = {case_of(p) for p in primary_ids}
    train = {case_of(p) for p in train_ids}
    from_train = sorted(set(base_cases) & train)
    non_primary = sorted(set(base_cases) - primary)
    members = sorted(set(from_train) | set(non_primary))
    counts = {"n_patients": len(members), "n_from_training_role": len(from_train),
              "n_non_primary": len(non_primary), "n_training_role": len(train),
              "n_training_role_not_baseline_eligible": len(train - set(base_cases))}
    for role, ids in excluded_ids.items():
        cases = {case_of(p) for p in ids}
        overlap = cases & set(members)
        if overlap:
            raise ValueError(f"auxiliary loader would use {len(overlap)} {role} patients")
        counts[f"n_{role}_excluded"] = len(cases & set(base_cases))
    hb = {int(c) for c in honest_broker_cases}
    if hb & set(members):
        raise ValueError("auxiliary loader would use honest-broker patients")
    part = dict(zip(baseline["case"].astype(int), baseline["partition"]))
    if any(part[c] != DEVELOPMENT for c in members):
        raise ValueError("auxiliary loader would use non-development patients")
    by_case = baseline.set_index("case")
    counts["n_events"] = int(by_case.loc[members, "event"].sum()) if members else 0
    counts["n_honest_broker_rows_dropped"] = int(baseline.attrs.get("n_honest_broker_dropped", 0))
    return AuxiliaryMembership(patient_ids=[base_cases[c] for c in members], counts=counts)


# --------------------------------------------------------------------------- dataset
class _ExplicitMembership:
    """Fold assignment presenting an explicit patient list as the training role of fold 0.

    Lets :class:`LandmarkDataset` serve an arbitrary patient list (the interface used is the
    one of :class:`lmdsurv.survival.splits.Splits` that :func:`lmdsurv.datasets.fold_patient_ids`
    reads).
    """

    n_outer = 1

    def __init__(self, patient_ids: Sequence[str], n_inner: int) -> None:
        self.patient_ids = list(patient_ids)
        self.n_inner = max(1, int(n_inner))

    def triplet_ids(self, k: int | str, j: int) -> tuple[list[str], list[str], list[str]]:
        return list(self.patient_ids), [], []


class BaselineAuxDataset(LandmarkDataset):
    """Pretreatment-only samples of the auxiliary patients with overall survival from the pretreatment scan.

    Samples follow the layout of :mod:`lmdsurv.models.batch` with the post-treatment visit of
    every region unobserved (zero images and biomarkers, ``observed`` false, no valid lesion
    instance). The landmark targets are replaced by ``baseline_interval`` (index on
    :attr:`baseline_cuts`), ``baseline_event`` and ``baseline_time`` (days from the pretreatment
    scan). Preprocessing uses the training-fold statistics ``stats`` of the main run.

    Args:
        table: :func:`load_baseline_cohort` table (rows of other patients are ignored).
        patient_ids: auxiliary patients (:func:`auxiliary_membership`).
        config: data configuration of the run.
        stats: fold statistics of the run's training dataset.
        store: crop store shared with the run's datasets.
        paths: workspace paths.
        cuts: interval grid (default: fitted on the auxiliary times with ``config.n_intervals``
            intervals and the forced horizons).
    """

    def __init__(self, table: pd.DataFrame, patient_ids: Sequence[str], config: DataConfig | Mapping | None, *,
                 stats: FoldStatistics, store: CropStore | None = None, paths: Paths | None = None,
                 cuts: Sequence[float] | None = None) -> None:
        cfg = config if isinstance(config, DataConfig) else DataConfig.from_mapping(config)
        if not patient_ids:
            raise ValueError("the auxiliary baseline cohort of this run is empty")
        super().__init__(table, _ExplicitMembership(patient_ids, cfg.n_inner), 0, "train", cfg, stats=stats,
                         store=store, paths=paths)
        self.fold = "baseline_aux"
        self.role = "baseline_aux"
        if cuts is None:
            cuts = make_interval_grid(self.time, self.event, n_intervals=cfg.n_intervals,
                                      forced_horizons=cfg.forced_horizons)
        self.baseline_cuts = np.asarray(cuts, dtype=float)
        self.baseline_interval, self.baseline_event = discretize(self.time, self.event, self.baseline_cuts)

    @property
    def n_baseline_intervals(self) -> int:
        return int(self.baseline_cuts.size - 1)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        sample = super().__getitem__(i)
        for region in self.regions:
            sample[f"{region}/observed"][1] = False
            for name in ("pet", "ct", "mask", "q"):
                sample[f"{region}/{name}"][1].zero_()
            if region == LESION:
                sample[f"{region}/instance_valid"][1] = False
        for key in _LANDMARK_TARGETS:
            sample.pop(key, None)
        sample["baseline_interval"] = torch.tensor(int(self.baseline_interval[i]), dtype=torch.long)
        sample["baseline_event"] = torch.tensor(float(self.baseline_event[i]), dtype=torch.float32)
        sample["baseline_time"] = torch.tensor(float(self.time[i]), dtype=torch.float32)
        return sample


def baseline_aux_loss(outputs: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Discrete-time negative log-likelihood of overall survival from the pretreatment scan."""
    if "baseline_hazard_logits" not in outputs:
        raise KeyError("the model outputs have no 'baseline_hazard_logits' (model_config.baseline_aux_head)")
    return discrete_time_nll(outputs["baseline_hazard_logits"], batch["baseline_interval"], batch["baseline_event"])


# --------------------------------------------------------------------------- trainer integration
class BaselineAuxiliary:
    """Auxiliary loader, head initialisation and loss term of one training run.

    Built by :meth:`for_run` (``None`` when ``data.baseline_aux`` is off). The trainer calls
    :meth:`model_run_config` before building the model, :meth:`init_head` after it,
    :meth:`start_epoch` at the start of every epoch and :meth:`add_loss` after the objective of
    every training batch. The loader order of an epoch depends only on the seed and the epoch
    number, so resumed runs draw the same auxiliary batches.
    """

    def __init__(self, dataset: BaselineAuxDataset, settings: BaselineAuxSettings, batch_size: int, seed: int,
                 num_workers: int = 0, counts: Mapping[str, int] | None = None) -> None:
        self.dataset = dataset
        self.settings = settings
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.counts = dict(counts or {})
        self._generator = torch.Generator()
        self._generator.manual_seed(self.seed)
        self.loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=collate_samples,
                                 drop_last=len(dataset) > self.batch_size, num_workers=num_workers,
                                 generator=self._generator, persistent_workers=num_workers > 0)
        self._iterator: Iterator[dict[str, torch.Tensor]] | None = None

    @classmethod
    def for_run(cls, cfg: Mapping[str, Any], data_cfg: DataConfig, cohort: pd.DataFrame, splits: Splits,
                fold: int | str, train_ds: LandmarkDataset, val_ds: LandmarkDataset, paths: Paths, seed: int
                ) -> "BaselineAuxiliary | None":
        """Auxiliary supervision of a run, or ``None`` when ``data.baseline_aux`` is off.

        Args:
            cfg: resolved run configuration.
            data_cfg: data configuration of the run.
            cohort: landmark cohort (:func:`lmdsurv.datasets.load_cohort`).
            splits: fold assignment of the run.
            fold: dataset fold of the run (outer index or ``"hb"``).
            train_ds, val_ds: training and validation datasets of the run.
            paths: workspace paths.
            seed: run seed.
        """
        settings = BaselineAuxSettings.from_config(cfg)
        if not settings.enabled:
            return None
        baseline = load_baseline_cohort(paths, data_cfg)
        test_ids = fold_patient_ids(splits, fold, "test", data_cfg.inner_val_fold)
        hb_cases = {case_of(p) for p in splits.honest_broker}
        hb_cases |= {int(c) for c, part in zip(cohort["case"], cohort["partition"]) if part == HONEST_BROKER}
        clinical = train_ds.tables.clinical
        if clinical is not None and "partition" in clinical.columns:
            hb_cases |= {int(c) for c, part in clinical["partition"].items() if normalize_partition(part) == HONEST_BROKER}
        membership = auxiliary_membership(baseline, cohort["patient_id"].tolist(), train_ds.patient_ids,
                                          {"validation": val_ds.patient_ids, "test": test_ids}, sorted(hb_cases))
        dataset = BaselineAuxDataset(baseline, membership.patient_ids, data_cfg, stats=train_ds.stats,
                                     store=train_ds.store, paths=paths)
        if set(dataset.cases) != {case_of(p) for p in membership.patient_ids}:
            raise ValueError("unexpected patients in the pretreatment dataset")
        dataset.preload()
        counts = dict(membership.counts)
        counts["n_honest_broker_cases_checked"] = len(hb_cases)
        batch_size = settings.batch_size or int(cfg["train"]["batch_size"])
        aux = cls(dataset, settings, batch_size, seed, int(data_cfg.num_workers), counts)
        logger.info("baseline auxiliary loader: %d patients (%d events) = %d of %d training-role patients + %d "
                    "non-primary development patients; excluded: %d validation, %d test (baseline-eligible), "
                    "%d honest-broker rows dropped, %d honest-broker cases checked; %d intervals, batch %d, "
                    "weight %g", counts["n_patients"], counts["n_events"], counts["n_from_training_role"],
                    counts["n_training_role"], counts["n_non_primary"], counts["n_validation_excluded"],
                    counts["n_test_excluded"], counts["n_honest_broker_rows_dropped"], len(hb_cases),
                    dataset.n_baseline_intervals, batch_size, settings.weight)
        return aux

    def model_run_config(self, cfg: Mapping[str, Any]) -> dict[str, Any]:
        """Copy of ``cfg`` whose ``model_config`` carries the data-derived ``baseline_aux_intervals``."""
        out = copy.deepcopy(dict(cfg))
        model_cfg = dict(out.get("model_config") or {})
        k = self.dataset.n_baseline_intervals
        if model_cfg.get("baseline_aux_intervals", k) != k:
            logger.info("model_config.baseline_aux_intervals=%s replaced by the data-derived value %d",
                        model_cfg["baseline_aux_intervals"], k)
        model_cfg["baseline_aux_intervals"] = k
        out["model_config"] = model_cfg
        return out

    def init_head(self, model: nn.Module, init_baseline: bool = True) -> None:
        """Check the model's baseline head and set its intercepts to the empirical auxiliary hazards."""
        head = getattr(model, "baseline_aux_head", None)
        if head is None:
            raise ValueError("data.baseline_aux requires a model with a baseline survival head")
        if head.n_intervals != self.dataset.n_baseline_intervals:
            raise ValueError(f"baseline head has {head.n_intervals} intervals, the auxiliary grid "
                             f"{self.dataset.n_baseline_intervals}")
        if init_baseline:
            from .trainer import empirical_hazards

            device = next(head.parameters()).device
            head.init_baseline(empirical_hazards(self.dataset.baseline_interval, self.dataset.baseline_event,
                                                 head.n_intervals).to(device))

    def start_epoch(self, epoch: int) -> None:
        """Reset the auxiliary loader order for ``epoch`` (deterministic given the seed)."""
        self._generator.manual_seed(self.seed * 100_003 + int(epoch))
        self._iterator = None

    def next_batch(self) -> dict[str, torch.Tensor]:
        """Next auxiliary batch (the loader restarts when exhausted)."""
        if self._iterator is None:
            self._iterator = iter(self.loader)
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.loader)
            return next(self._iterator)

    def add_loss(self, res: LossOutput, model: nn.Module, device: torch.device, amp_dtype: torch.dtype | None,
                 augmenter: Any = None, regions: Sequence[str] = ()) -> LossOutput:
        """Objective ``res`` plus the weighted auxiliary term on the next auxiliary batch (term ``baseline_aux``)."""
        batch = prepare_batch(self.next_batch(), device)
        if augmenter is not None and regions:
            batch = augmenter(batch, regions)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            outputs = model(batch)
        loss = baseline_aux_loss(outputs, batch)
        terms = dict(res.terms)
        terms["baseline_aux"] = float(loss.detach())
        return LossOutput(total=res.total + self.settings.weight * loss, terms=terms)

    def summary(self) -> dict[str, Any]:
        """Record of ``meta.json["baseline_aux"]``: counts, interval grid and settings."""
        return {**self.counts, "cuts": self.dataset.baseline_cuts.tolist(), "batch_size": self.batch_size,
                "lambda_baseline_aux": self.settings.weight,
                "patients": list(self.dataset.patient_ids)}


__all__ = [
    "AuxiliaryMembership", "BaselineAuxDataset", "BaselineAuxSettings", "BaselineAuxiliary", "DATA_SETTINGS",
    "LOSS_SETTINGS", "TARGET_KEYS", "auxiliary_membership", "baseline_aux_loss", "load_baseline_cohort",
    "validate_baseline_aux_settings", "without_settings",
]
