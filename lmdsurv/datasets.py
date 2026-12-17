"""Landmark dataset over region crops, quantitative features, clinical slots and residual survival.

One sample is one patient of the post-treatment landmark cohort, laid out as documented in
:mod:`lmdsurv.models.batch` (without the leading batch dimension). Samples are stacked with
:func:`lmdsurv.models.batch.collate_samples`.

Inputs on disk (all locations configurable through :class:`DataConfig`):

* cohort table ``derived/cohort.parquet`` (see :func:`load_cohort`), or, when it is absent,
  the clinical and endpoint tables ``derived/clinical.parquet`` / ``derived/endpoints.parquet``;
* region crops ``crops/<PatientID>/<visit>/<region>.npz`` (see :func:`read_crop`);
* feature tables ``features/biomarkers.parquet``, ``features/biomarkers_lesions.parquet``,
  ``features/organ_context.parquet`` and ``features/longitudinal.parquet``.

Crop file contract (keys of one ``.npz``)::

    pet       float32 [D, H, W]     PET in SUV (clipped for deep-learning input)
    ct        float32 [D, H, W]     CT in HU, soft-tissue window
    ct_lung   float32 [D, H, W]     CT in HU, lung window (lung regions; optional)
    mask      uint8   [D, H, W]     binary region mask
    observed  bool    []            visit-region observation flag (optional, default True)
    spacing   float   [3]           voxel spacing in mm (z, y, x; optional, default 2 mm)
    origin, bbox                    crop placement metadata (not used for learning)

For ``lesion.npz`` the image arrays are stacked over connected lesion instances
(``[n, D, H, W]``, ``n`` may be zero for an observed scan without residual lesion) and the
per-instance biomarkers are stored as length-``n`` arrays named ``suvmax``, ``suvpeak``,
``suvmean``, ``mtv_ml`` and ``tlg`` (a ``lesion_`` prefix, ``mtv`` for ``mtv_ml`` or a
``biomarkers`` matrix with ``biomarker_names`` are also accepted). Biomarkers that are
absent from the file are measured on the instance crop.

Quantitative biomarker vectors ``q`` (length :data:`Q_DIM`, unused positions zero) follow a
region-specific layout (:data:`Q_FIELDS`): PET lesion biomarkers for ``lesion`` and
``tumour_burden``, organ-context measurements for the organ regions and crop-derived
context measurements for ``thorax``. Positive-valued quantities are ``log1p``-transformed;
every field is standardised with training-fold statistics and missing values become 0.

Observation semantics: a missing crop file, an ``observed=False`` flag or an empty organ
mask make the visit-region unobserved (zero tensors). An observed post-treatment scan
without residual lesion has ``lesion/observed=True`` without valid instances, whereas the
empty ``tumour_burden`` region is unobserved.
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import (
    CLINICAL_SLOTS,
    CROP_SIZE_LESION,
    CROP_SIZE_ORGAN,
    CROP_SPACING_MM,
    CT_LUNG_WINDOW,
    CT_SOFT_TISSUE_WINDOW,
    DEFAULT_SEED,
    FORCED_HORIZONS_DAYS,
    N_INNER_FOLDS,
    N_INTERVALS,
    N_OUTER_FOLDS,
    PATIENT_PREFIX,
    REGIONS,
    VISITS,
    Paths,
    case_from_patient_id,
    get_paths,
)
from .survival.discrete import discretize, ipcw_training_weights, make_interval_grid
from .survival.splits import FINAL, HONEST_BROKER, Splits, normalize_partition

logger = logging.getLogger("lmdsurv.datasets")

ROLES = ("train", "val", "test")
LESION = "lesion"
TUMOUR_BURDEN = "tumour_burden"
LUNG_REGIONS = ("lung_ipsi", "lung_contra")
ORGAN_CONTEXT_REGIONS = ("lung_ipsi", "lung_contra", "heart", "mediastinum")

#: Length of every biomarker vector ``q``.
Q_DIM = 8

#: Region-specific biomarker layout (field names; positions beyond the list are zero).
Q_FIELDS: dict[str, tuple[str, ...]] = {
    LESION: ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg", "hu_mean"),
    TUMOUR_BURDEN: ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg", "lesion_count", "hu_mean"),
    **{r: ("suvmean", "suvmax", "suvp95", "volume_ml", "hu_mean", "frac_suv_gt2p5", "frac_suv_gt1p5",
           "lesion_ml") for r in ORGAN_CONTEXT_REGIONS},
    "thorax": ("suvmean", "suvmax", "suvp95", "volume_ml", "hu_mean", "frac_suv_gt2p5", "frac_suv_gt1p5"),
}

#: Fields that are standardised without the ``log1p`` transform (may be negative or bounded).
LINEAR_FIELDS = frozenset({"hu_mean", "frac_suv_gt2p5", "frac_suv_gt1p5"})

#: Column of ``biomarkers.parquet`` holding each tumour-burden field.
BURDEN_COLUMNS = {"suvmax": "suvmax_max", "suvpeak": "suvpeak_max", "suvmean": "suvmean_union",
                  "mtv_ml": "mtv_sum", "tlg": "tlg_sum", "lesion_count": "lesion_count"}

#: Patient-level quantities used as auxiliary regression targets.
AUX_QUANTITIES = ("suvpeak_max", "mtv_sum", "tlg_sum")
#: Auxiliary target kinds: log1p value at each visit and the change on the log1p scale.
AUX_KINDS = ("pre", "post", "change")

#: Accepted aliases of crop-file keys.
_CROP_KEY_ALIASES = {
    "pet": ("pet", "pet_suv", "suv"),
    "ct": ("ct", "ct_soft", "ct_hu"),
    "ct_lung": ("ct_lung", "ct_lung_window"),
    "mask": ("mask", "masks", "label", "labels_mask"),
    "observed": ("observed", "is_observed"),
    "spacing": ("spacing", "spacing_mm", "spacing_zyx"),
}
_LESION_BIOMARKER_ALIASES = {
    "suvmax": ("suvmax", "lesion_suvmax", "suv_max"),
    "suvpeak": ("suvpeak", "lesion_suvpeak", "suv_peak"),
    "suvmean": ("suvmean", "lesion_suvmean", "suv_mean"),
    "mtv_ml": ("mtv_ml", "mtv", "lesion_mtv_ml", "lesion_mtv"),
    "tlg": ("tlg", "lesion_tlg"),
}

#: Candidate column names of the canonical cohort fields.
_COHORT_ALIASES = {
    "time": ("residual_time_days", "residual_days", "time_residual_days", "residual_time", "time"),
    "event": ("residual_event", "event_residual", "event", "os_event"),
    "entry": ("landmark_day", "landmark_days", "entry_day", "entry", "post_pet_day", "post_scan_day"),
    "dt": ("scan_interval_days", "dt_days", "dt", "interval_days"),
    "os_days": ("os_days", "os_time_days", "overall_survival_days"),
}
_COHORT_FILTER_COLUMNS = ("primary_cohort", "in_primary_cohort", "primary", "is_primary", "primary_landmark",
                          "modelling_cohort", "landmark_cohort", "in_landmark_cohort", "landmark_eligible")


# --------------------------------------------------------------------------- configuration
@dataclass
class DataConfig:
    """Data-loading and preprocessing settings (the ``data`` section of a run configuration).

    Paths default to the workspace layout of :class:`lmdsurv.config.Paths` when ``None``.
    ``image_dtype`` is the dtype of the emitted PET/CT/mask tensors; with ``"float16"`` use
    :func:`prepare_batch` to move batches to the device as float32.
    """

    regions: tuple[str, ...] = REGIONS
    organ_size: int = CROP_SIZE_ORGAN
    lesion_size: int = CROP_SIZE_LESION
    max_lesions: int = 8
    cache: bool = True
    cache_dtype: str = "float16"
    preload_threads: int = 8
    num_workers: int = 0
    image_dtype: str = "float16"
    pet_scale: float = 1.0
    ct_stats_max_patients: int = 64
    cohort_path: str | None = None
    clinical_path: str | None = None
    endpoints_path: str | None = None
    crops_dir: str | None = None
    features_dir: str | None = None
    feature_suffix: str = ""
    splits_path: str | None = None
    split_seed: int = DEFAULT_SEED
    n_outer: int = N_OUTER_FOLDS
    n_inner: int = N_INNER_FOLDS
    inner_val_fold: int = 0
    cohort_filter: str | None = "auto"
    require_post_crops: bool = True
    n_intervals: int = N_INTERVALS
    forced_horizons: tuple[float, ...] = FORCED_HORIZONS_DAYS
    aux_quantities: tuple[str, ...] = AUX_QUANTITIES
    aux_kinds: tuple[str, ...] = AUX_KINDS

    def __post_init__(self) -> None:
        self.regions = tuple(self.regions)
        bad = [r for r in self.regions if r not in REGIONS]
        if bad or not self.regions:
            raise ValueError(f"data.regions must be a non-empty subset of {REGIONS}, got {self.regions}")
        self.forced_horizons = tuple(float(h) for h in self.forced_horizons)
        self.aux_quantities = tuple(self.aux_quantities)
        self.aux_kinds = tuple(self.aux_kinds)
        bad_kinds = [k for k in self.aux_kinds if k not in AUX_KINDS]
        if bad_kinds:
            raise ValueError(f"data.aux_kinds must be a subset of {AUX_KINDS}")
        if self.cache_dtype not in ("float16", "float32"):
            raise ValueError("data.cache_dtype must be 'float16' or 'float32'")
        if self.image_dtype not in ("float16", "float32"):
            raise ValueError("data.image_dtype must be 'float16' or 'float32'")
        if self.max_lesions < 1:
            raise ValueError("data.max_lesions must be positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping | None) -> "DataConfig":
        mapping = dict(mapping or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - names)
        if unknown:
            logger.warning("DataConfig: ignoring unknown settings %s", unknown)
        kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mapping.items() if k in names}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings with sequences represented as lists."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def clinical_names(self) -> tuple[str, ...]:
        """Ordered clinical input slots."""
        return tuple(CLINICAL_SLOTS)

    # ---------------------------------------------------------------- resolved paths
    def crops_root(self, paths: Paths) -> Path:
        return Path(self.crops_dir) if self.crops_dir else paths.crops

    def features_root(self, paths: Paths) -> Path:
        return Path(self.features_dir) if self.features_dir else paths.features

    def feature_table(self, paths: Paths, name: str) -> Path:
        return self.features_root(paths) / f"{name}{self.feature_suffix}.parquet"

    def aux_names(self) -> list[str]:
        return [f"{q}_{k}" for k in self.aux_kinds for q in self.aux_quantities]


def crop_size(region: str, cfg: DataConfig) -> int:
    """Cubic crop edge length (voxels) of ``region``."""
    return cfg.lesion_size if region == LESION else cfg.organ_size


def ct_window(region: str) -> str:
    """CT normalisation window of ``region`` (``"lung"`` or ``"soft"``)."""
    return "lung" if region in LUNG_REGIONS else "soft"


# --------------------------------------------------------------------------- identifiers
def case_of(patient_id: Any) -> int:
    """Trial case number of a patient identifier (accepts zero-padded imaging identifiers)."""
    if isinstance(patient_id, (int, np.integer)):
        return int(patient_id)
    return case_from_patient_id(str(patient_id))


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    raise ValueError(f"unsupported table format: {path}")


def _first_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


# --------------------------------------------------------------------------- cohort
def load_cohort(paths: Paths | None = None, config: DataConfig | Mapping | None = None) -> pd.DataFrame:
    """Landmark cohort with canonical columns.

    Returns one row per patient with ``patient_id``, ``case``, ``partition``
    (``development``/``honest_broker``), ``time`` (residual time ``Y - L`` in days),
    ``event`` (residual event indicator), ``entry`` (landmark ``L`` in days from baseline)
    and ``dt`` (scan interval in days, may be NaN), sorted by ``patient_id``.

    Source: ``cohort_path`` (default ``derived/cohort.parquet``). Column names are matched
    against common aliases (``residual_time_days``/``time``, ``landmark_day``/``post_pet_day``
    ...); when residual time is absent it is derived as ``os_days - landmark``. An inclusion
    flag column (``primary_cohort``, ``in_primary_cohort`` ...; ``cohort_filter``) restricts
    the rows. Without a cohort table, the cohort is derived from ``derived/clinical.parquet``
    and ``derived/endpoints.parquet`` (landmark = post-treatment PET day) and, when
    ``require_post_crops`` is set, restricted to patients with post-treatment crops.
    Patients with a residual time below zero or missing survival data are excluded.
    """
    paths = paths or get_paths()
    cfg = config if isinstance(config, DataConfig) else DataConfig.from_mapping(config)
    cohort_path = Path(cfg.cohort_path) if cfg.cohort_path else paths.derived / "cohort.parquet"
    if cohort_path.exists():
        raw = _read_table(cohort_path)
        source = str(cohort_path)
        flag = cfg.cohort_filter
        if flag == "auto":
            flag = _first_column(raw, _COHORT_FILTER_COLUMNS)
        if flag:
            if flag not in raw.columns:
                raise KeyError(f"cohort filter column {flag!r} not found in {cohort_path}")
            raw = raw[raw[flag].fillna(False).astype(bool)]
        apply_crop_filter = False
    else:
        raw = _cohort_from_clinical(paths, cfg)
        source = "clinical+endpoints"
        apply_crop_filter = cfg.require_post_crops
    df = _canonical_cohort(raw, source)
    if apply_crop_filter:
        index = crop_directory_index(cfg.crops_root(paths))
        has_post = np.array([(cfg.crops_root(paths) / index[c] / "post").is_dir() if c in index else False
                             for c in df["case"]])
        if index and not has_post.all():
            logger.info("cohort: %d of %d patients without post-treatment crops excluded",
                        int((~has_post).sum()), len(df))
        df = df[has_post].reset_index(drop=True) if index else df.iloc[0:0]
    if df.empty:
        raise ValueError(f"the landmark cohort ({source}) is empty"
                         + (" (no patient has post-treatment crops)" if apply_crop_filter else ""))
    logger.info("cohort from %s: %d patients (%d development, %d honest-broker), %d residual events",
                source, len(df), int((df["partition"] != HONEST_BROKER).sum()),
                int((df["partition"] == HONEST_BROKER).sum()), int(df["event"].sum()))
    return df


def _cohort_from_clinical(paths: Paths, cfg: DataConfig) -> pd.DataFrame:
    clinical_path = Path(cfg.clinical_path) if cfg.clinical_path else paths.derived / "clinical.parquet"
    endpoints_path = Path(cfg.endpoints_path) if cfg.endpoints_path else paths.derived / "endpoints.parquet"
    missing = [str(p) for p in (clinical_path, endpoints_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"no cohort table and no clinical/endpoint tables: missing {missing}")
    clin = _read_table(clinical_path)
    ends = _read_table(endpoints_path)
    keep_clin = [c for c in ("patient_id", "partition", "post_pet_day", "scan_interval_days") if c in clin.columns]
    keep_end = [c for c in ("patient_id", "os_days", "os_event", "partition") if c in ends.columns]
    df = clin[keep_clin].merge(ends[keep_end], on="patient_id", how="inner", suffixes=("", "_endpoint"))
    if "partition" not in df.columns and "partition_endpoint" in df.columns:
        df["partition"] = df["partition_endpoint"]
    return df


def _canonical_cohort(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    if "patient_id" not in raw.columns:
        raise KeyError(f"cohort table ({source}) has no 'patient_id' column")
    cols = {k: _first_column(raw, v) for k, v in _COHORT_ALIASES.items()}
    if cols["entry"] is None:
        raise KeyError(f"cohort table ({source}) has no landmark column (one of {_COHORT_ALIASES['entry']})")
    if cols["event"] is None:
        raise KeyError(f"cohort table ({source}) has no event column (one of {_COHORT_ALIASES['event']})")
    entry = pd.to_numeric(raw[cols["entry"]], errors="coerce").astype(float)
    if cols["time"] is not None:
        residual = pd.to_numeric(raw[cols["time"]], errors="coerce").astype(float)
    elif cols["os_days"] is not None:
        residual = pd.to_numeric(raw[cols["os_days"]], errors="coerce").astype(float) - entry
    else:
        raise KeyError(f"cohort table ({source}) has neither residual time nor os_days")
    if "partition" in raw.columns:
        partition = raw["partition"].map(normalize_partition)
    elif "honest_broker" in raw.columns:
        partition = raw["honest_broker"].astype(bool).map(normalize_partition)
    else:
        raise KeyError(f"cohort table ({source}) has no 'partition' or 'honest_broker' column")
    df = pd.DataFrame({
        "patient_id": raw["patient_id"].astype(str).to_numpy(),
        "partition": partition.to_numpy(),
        "time": residual.to_numpy(),
        "event": pd.to_numeric(raw[cols["event"]], errors="coerce").to_numpy(dtype=float),
        "entry": entry.to_numpy(),
        "dt": (pd.to_numeric(raw[cols["dt"]], errors="coerce").to_numpy(dtype=float)
               if cols["dt"] is not None else np.full(len(raw), np.nan)),
    })
    df["case"] = [case_of(p) for p in df["patient_id"]]
    ok = np.isfinite(df["time"]) & np.isfinite(df["event"]) & np.isfinite(df["entry"]) & (df["time"] >= 0)
    if (~ok).any():
        logger.info("cohort (%s): %d rows without a valid residual endpoint excluded", source, int((~ok).sum()))
    df = df[ok].copy()
    df["event"] = (df["event"] > 0).astype(int)
    if df["case"].duplicated().any():
        dup = df.loc[df["case"].duplicated(), "patient_id"].tolist()[:5]
        raise ValueError(f"duplicated patients in cohort table ({source}): {dup}")
    return df.sort_values("patient_id", kind="mergesort").reset_index(drop=True)


def crop_directory_index(root: Path) -> dict[int, str]:
    """Map trial case numbers to crop directory names under ``root`` (empty if absent)."""
    out: dict[int, str] = {}
    if not root.is_dir():
        return out
    for entry in os.scandir(root):
        if entry.is_dir() and entry.name.startswith(PATIENT_PREFIX):
            try:
                out[case_of(entry.name)] = entry.name
            except ValueError:
                continue
    return out


def fold_patient_ids(splits: Splits, fold: int | str, role: str, inner_val_fold: int = 0) -> list[str]:
    """Patients of ``role`` (``train``/``val``/``test``) for outer fold ``fold``.

    ``fold`` is an outer-fold index or ``"hb"``/``"final"``: training and validation then use
    the inner split over the complete development partition and the test role is the
    honest-broker partition.
    """
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    key: int | str = FINAL if str(fold).lower() in ("hb", FINAL, "honest_broker") else int(fold)
    if key != FINAL and not 0 <= int(key) < splits.n_outer:
        raise ValueError(f"fold {fold} outside 0..{splits.n_outer - 1}")
    if not 0 <= inner_val_fold < splits.n_inner:
        raise ValueError(f"inner_val_fold {inner_val_fold} outside 0..{splits.n_inner - 1}")
    train, val, test = splits.triplet_ids(key, inner_val_fold)
    return {"train": train, "val": val, "test": test}[role]


# --------------------------------------------------------------------------- crops
@dataclass
class CropRecord:
    """One visit-region crop after loading, shape normalisation and biomarker extraction.

    ``pet``/``ct``/``mask`` are ``[D, H, W]`` (``[n, D, H, W]`` for lesions), ``q_raw`` holds
    the untransformed biomarker fields ``[F]`` (``[n, F]`` for lesions).
    """

    observed: bool
    pet: np.ndarray | None = None
    ct: np.ndarray | None = None
    mask: np.ndarray | None = None
    q_raw: np.ndarray | None = None

    @property
    def n_instances(self) -> int:
        return 0 if self.mask is None or self.mask.ndim == 3 else int(self.mask.shape[0])

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.pet, self.ct, self.mask, self.q_raw) if a is not None)


def _npz_get(data: Mapping[str, np.ndarray], key: str) -> np.ndarray | None:
    for alias in _CROP_KEY_ALIASES[key]:
        if alias in data:
            return np.asarray(data[alias])
    return None


def read_crop(path: Path) -> dict[str, Any]:
    """Read one crop file into a dict with canonical keys.

    Returns ``pet``, ``ct``, ``ct_lung`` (or ``None``), ``mask`` (bool), ``observed`` (bool),
    ``spacing`` (3 floats) and ``extra`` (all other arrays, e.g. lesion biomarkers).

    Raises:
        KeyError: when the PET image or the mask is absent (the expected keys are listed in
            the module documentation).
    """
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    pet = _npz_get(data, "pet")
    mask = _npz_get(data, "mask")
    if pet is None or mask is None:
        raise KeyError(f"{path}: crop files need 'pet' and 'mask' arrays (found keys {sorted(data)})")
    ct = _npz_get(data, "ct")
    if ct is None:
        ct = np.full(pet.shape, CT_SOFT_TISSUE_WINDOW[0], dtype=np.float32)
        logger.debug("%s: no CT array; filled with air", path)
    ct_lung = _npz_get(data, "ct_lung")
    observed = _npz_get(data, "observed")
    spacing = _npz_get(data, "spacing")
    used = {a for k in _CROP_KEY_ALIASES.values() for a in k}
    return {
        "pet": pet, "ct": ct, "ct_lung": ct_lung, "mask": mask > 0,
        "observed": bool(np.asarray(observed).reshape(-1)[0]) if observed is not None and observed.size else True,
        "spacing": (tuple(float(s) for s in np.asarray(spacing, dtype=float).reshape(-1)[:3])
                    if spacing is not None and np.asarray(spacing).size >= 3 else (CROP_SPACING_MM,) * 3),
        "extra": {k: v for k, v in data.items() if k not in used},
    }


def center_fit(array: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    """Centre-crop or pad the last three axes of ``array`` to ``size`` voxels each."""
    out = array
    for axis in range(array.ndim - 3, array.ndim):
        n = out.shape[axis]
        if n > size:
            start = (n - size) // 2
            out = np.take(out, np.arange(start, start + size), axis=axis)
        elif n < size:
            before = (size - n) // 2
            pad = [(0, 0)] * out.ndim
            pad[axis] = (before, size - n - before)
            out = np.pad(out, pad, mode="constant", constant_values=fill)
    return out


def _region_stats_from_crop(pet: np.ndarray, ct: np.ndarray, mask: np.ndarray,
                            spacing: Sequence[float]) -> dict[str, float]:
    """Context measurements within ``mask`` on the crop (organ-context field names)."""
    m = mask.astype(bool)
    n = int(m.sum())
    voxel_ml = float(np.prod(spacing)) / 1000.0
    if n == 0:
        return {"volume_ml": 0.0}
    v = pet[m].astype(np.float64)
    return {
        "suvmean": float(v.mean()), "suvmax": float(v.max()), "suvp95": float(np.percentile(v, 95)),
        "volume_ml": n * voxel_ml, "hu_mean": float(ct[m].astype(np.float64).mean()),
        "frac_suv_gt2p5": float((v > 2.5).mean()), "frac_suv_gt1p5": float((v > 1.5).mean()),
    }


def _lesion_stats_from_crop(pet: np.ndarray, mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
    """PET lesion biomarkers measured on one instance crop."""
    from .features.biomarkers import suv_peak

    m = mask.astype(bool)
    if not m.any():
        return {k: 0.0 for k in ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg")}
    v = pet[m].astype(np.float64)
    mtv = float(m.sum()) * float(np.prod(spacing)) / 1000.0
    mean = float(v.mean())
    return {"suvmax": float(v.max()), "suvpeak": suv_peak(pet.astype(np.float32), m, spacing),
            "suvmean": mean, "mtv_ml": mtv, "tlg": mtv * mean}


def _lesion_extra_biomarkers(extra: Mapping[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """Per-instance biomarker arrays stored in a lesion crop file (length ``n``)."""
    out: dict[str, np.ndarray] = {}
    if "biomarkers" in extra and "biomarker_names" in extra:
        mat = np.asarray(extra["biomarkers"], dtype=float).reshape(n, -1) if n else np.zeros((0, 0))
        names = [str(s) for s in np.asarray(extra["biomarker_names"]).reshape(-1)]
        for field_name, aliases in _LESION_BIOMARKER_ALIASES.items():
            for a in aliases:
                if a in names and mat.shape[1] > names.index(a):
                    out[field_name] = mat[:, names.index(a)]
                    break
    for field_name, aliases in _LESION_BIOMARKER_ALIASES.items():
        if field_name in out:
            continue
        for a in aliases:
            if a in extra and np.asarray(extra[a]).reshape(-1).size == n:
                out[field_name] = np.asarray(extra[a], dtype=float).reshape(-1)
                break
    return out


class FeatureTables:
    """Per-visit and per-patient feature tables, keyed by trial case number."""

    def __init__(self, clinical: pd.DataFrame | None, biomarkers: pd.DataFrame | None,
                 organ: pd.DataFrame | None, longitudinal: pd.DataFrame | None) -> None:
        self.clinical = clinical
        self.biomarkers = biomarkers
        self.organ = organ
        self.longitudinal = longitudinal

    @staticmethod
    def _index_visits(df: pd.DataFrame | None, name: str) -> pd.DataFrame | None:
        if df is None:
            return None
        if not {"patient_id", "visit"} <= set(df.columns):
            logger.warning("%s lacks patient_id/visit columns; ignored", name)
            return None
        df = df.copy()
        df["case"] = [case_of(p) for p in df["patient_id"]]
        if "perturbation" in df.columns and (df["perturbation"] == "none").any():
            df = df[df["perturbation"] == "none"]
        return df.drop_duplicates(["case", "visit"], keep="last").set_index(["case", "visit"]).sort_index()

    @classmethod
    def load(cls, paths: Paths, cfg: DataConfig) -> "FeatureTables":
        def read(path: Path) -> pd.DataFrame | None:
            if path.exists():
                return _read_table(path)
            logger.info("feature table %s not found", path)
            return None

        clinical_path = Path(cfg.clinical_path) if cfg.clinical_path else paths.derived / "clinical.parquet"
        clinical = read(clinical_path)
        if clinical is not None:
            clinical = clinical.copy()
            clinical["case"] = [case_of(p) for p in clinical["patient_id"]]
            clinical = clinical.drop_duplicates("case", keep="last").set_index("case").sort_index()
        longitudinal = read(cfg.feature_table(paths, "longitudinal"))
        if longitudinal is not None:
            longitudinal = longitudinal.copy()
            longitudinal["case"] = [case_of(p) for p in longitudinal["patient_id"]]
            longitudinal = longitudinal.drop_duplicates("case", keep="last").set_index("case").sort_index()
        return cls(
            clinical=clinical,
            biomarkers=cls._index_visits(read(cfg.feature_table(paths, "biomarkers")), "biomarkers"),
            organ=cls._index_visits(read(cfg.feature_table(paths, "organ_context")), "organ_context"),
            longitudinal=longitudinal,
        )

    def visit_row(self, table: str, case: int, visit: str) -> pd.Series | None:
        df = getattr(self, table)
        if df is None:
            return None
        try:
            return df.loc[(case, visit)]
        except KeyError:
            return None


class CropStore:
    """Loads crops for one run, extracts raw biomarker vectors and optionally caches them in RAM.

    The store is shared by the train, validation and test datasets of a run so that every
    crop is read from disk at most once when ``cache`` is enabled. Raw biomarker vectors are
    always memoised (they are small and some fields are measured on the crop).
    """

    def __init__(self, paths: Paths, cfg: DataConfig, tables: FeatureTables) -> None:
        self.paths = paths
        self.cfg = cfg
        self.tables = tables
        self.root = cfg.crops_root(paths)
        self.index = crop_directory_index(self.root)
        self._cache: dict[tuple[int, str, str], CropRecord] = {}
        self._q_memo: dict[tuple[int, str, str], tuple[bool, np.ndarray | None]] = {}
        self._dtype = np.float16 if cfg.cache_dtype == "float16" else np.float32
        if not self.index:
            logger.warning("no crop directories found under %s; all image inputs will be unobserved", self.root)

    # ------------------------------------------------------------------ loading
    def crop_path(self, case: int, visit: str, region: str) -> Path | None:
        name = self.index.get(case)
        if name is None:
            return None
        return self.root / name / visit / f"{region}.npz"

    def get(self, case: int, visit: str, region: str) -> CropRecord:
        """Crop record of one visit-region (served from the cache when enabled)."""
        key = (case, visit, region)
        rec = self._cache.get(key)
        if rec is None:
            rec = self._load(case, visit, region)
            if self.cfg.cache:
                self._cache[key] = rec
        return rec

    def q_raw(self, case: int, visit: str, region: str) -> tuple[bool, np.ndarray | None]:
        """``(observed, raw biomarker fields)`` without keeping the images."""
        key = (case, visit, region)
        if key not in self._q_memo:
            rec = self.get(case, visit, region)
            self._q_memo[key] = (rec.observed, rec.q_raw)
        return self._q_memo[key]

    def preload(self, cases: Iterable[int]) -> None:
        """Fill the cache for ``cases`` with a thread pool (no-op when caching is disabled)."""
        if not self.cfg.cache:
            return
        keys = [(c, v, r) for c in cases for v in VISITS for r in self.cfg.regions
                if (c, v, r) not in self._cache]
        if not keys:
            return
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.preload_threads)) as pool:
            for key, rec in zip(keys, pool.map(lambda k: self._load(*k), keys)):
                self._cache[key] = rec
        mb = sum(r.nbytes() for r in self._cache.values()) / 2 ** 20
        logger.info("cached %d visit-region crops (%.0f MiB) in %.1f s", len(keys), mb, time.time() - t0)

    def _load(self, case: int, visit: str, region: str) -> CropRecord:
        path = self.crop_path(case, visit, region)
        if path is None or not path.exists():
            return CropRecord(observed=False)
        try:
            crop = read_crop(path)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("unreadable crop %s (%s); treated as unobserved", path, exc)
            return CropRecord(observed=False)
        if not crop["observed"]:
            return CropRecord(observed=False)
        size = crop_size(region, self.cfg)
        ct_hu = crop["ct"]
        if region in LUNG_REGIONS:
            ct_hu = crop["ct_lung"] if crop["ct_lung"] is not None else np.clip(ct_hu, *CT_LUNG_WINDOW)
        pet = np.clip(np.nan_to_num(crop["pet"].astype(np.float32), nan=0.0), 0.0, None)
        ct_hu = np.nan_to_num(ct_hu.astype(np.float32), nan=CT_SOFT_TISSUE_WINDOW[0])
        mask = crop["mask"]
        if region == LESION:
            return self._lesion_record(case, visit, pet, ct_hu, mask, crop, size)
        if pet.ndim != 3:
            raise ValueError(f"{path}: expected a 3-D crop, got shape {pet.shape}")
        if not mask.any():
            # An empty organ mask or an empty lesion union is an inapplicable region.
            return CropRecord(observed=False)
        q = self._region_q(case, visit, region, pet, ct_hu, mask, crop["spacing"])
        air = CT_LUNG_WINDOW[0] if region in LUNG_REGIONS else CT_SOFT_TISSUE_WINDOW[0]
        return CropRecord(
            observed=True,
            pet=center_fit(pet, size).astype(self._dtype),
            ct=center_fit(ct_hu, size, fill=air).astype(self._dtype),
            mask=center_fit(mask, size).astype(np.uint8),
            q_raw=q,
        )

    def _lesion_record(self, case: int, visit: str, pet: np.ndarray, ct_hu: np.ndarray, mask: np.ndarray,
                       crop: Mapping[str, Any], size: int) -> CropRecord:
        if pet.ndim == 3:
            pet, ct_hu, mask = pet[None], ct_hu[None], mask[None]
        if pet.ndim != 4 or mask.shape != pet.shape or ct_hu.shape != pet.shape:
            raise ValueError(f"lesion crop of case {case} {visit}: inconsistent shapes "
                             f"pet {pet.shape}, ct {ct_hu.shape}, mask {mask.shape}")
        n = pet.shape[0]
        stored = _lesion_extra_biomarkers(crop["extra"], n)
        fields_ = Q_FIELDS[LESION]
        q = np.full((n, len(fields_)), np.nan)
        for i in range(n):
            missing = [f for f in fields_[:5] if f not in stored]
            measured = _lesion_stats_from_crop(pet[i], mask[i], crop["spacing"]) if missing else {}
            for j, f in enumerate(fields_[:5]):
                q[i, j] = stored[f][i] if f in stored else measured[f]
            m = mask[i]
            q[i, 5] = float(ct_hu[i][m].mean()) if m.any() else np.nan
        # Keep the largest instances when the instance count exceeds the cap.
        volume = mask.reshape(n, int(np.prod(mask.shape[1:]))).sum(1)
        order = np.argsort(-volume, kind="mergesort")[: self.cfg.max_lesions]
        keep = order[volume[order] > 0] if n else order
        if len(keep) < n:
            logger.debug("case %d %s: %d of %d lesion instances kept", case, visit, len(keep), n)
        return CropRecord(
            observed=True,
            pet=center_fit(pet[keep], size).astype(self._dtype),
            ct=center_fit(ct_hu[keep], size, fill=CT_SOFT_TISSUE_WINDOW[0]).astype(self._dtype),
            mask=center_fit(mask[keep], size).astype(np.uint8),
            q_raw=q[keep],
        )

    def _region_q(self, case: int, visit: str, region: str, pet: np.ndarray, ct_hu: np.ndarray,
                  mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
        fields_ = Q_FIELDS[region]
        values: dict[str, float] = {}
        if region == TUMOUR_BURDEN:
            row = self.tables.visit_row("biomarkers", case, visit)
            if row is not None:
                values = {f: float(row[c]) for f, c in BURDEN_COLUMNS.items() if c in row.index}
            if not values:
                values = _lesion_stats_from_crop(pet, mask, spacing)
                values["lesion_count"] = float(_count_components(mask))
            values["hu_mean"] = float(ct_hu[mask].mean())
        elif region in ORGAN_CONTEXT_REGIONS:
            row = self.tables.visit_row("organ", case, visit)
            if row is not None:
                values = {f: float(row[f"{region}_{f}"]) for f in fields_ if f"{region}_{f}" in row.index}
            if not values or all(not math.isfinite(v) for v in values.values()):
                values = _region_stats_from_crop(pet, ct_hu, mask, spacing)
        else:
            values = _region_stats_from_crop(pet, ct_hu, mask, spacing)
        return np.array([values.get(f, np.nan) for f in fields_], dtype=float)


def _count_components(mask: np.ndarray) -> int:
    from scipy import ndimage

    _, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    return int(n)


# --------------------------------------------------------------------------- fold statistics
def _standardise(values: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """``(x - mean) / sd`` with non-finite results set to 0."""
    z = (values - mean) / sd
    return np.where(np.isfinite(z), z, 0.0)


def _mean_sd(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore"), _quiet_nan_warnings():
        mean = np.nanmean(x, axis=axis)
        sd = np.nanstd(x, axis=axis)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    return mean, sd


class _quiet_nan_warnings:
    def __enter__(self) -> None:
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *exc: Any) -> None:
        self._ctx.__exit__(*exc)


def transform_q(region: str, raw: np.ndarray) -> np.ndarray:
    """Apply the per-field transform (``log1p`` of non-negative quantities) to raw fields."""
    out = np.array(raw, dtype=float, copy=True)
    for j, f in enumerate(Q_FIELDS[region]):
        if f not in LINEAR_FIELDS:
            out[..., j] = np.log1p(np.clip(out[..., j], 0.0, None))
    return out


@dataclass
class FoldStatistics:
    """Preprocessing statistics estimated on the training patients of one fold.

    Holds the discrete-time interval grid, the standardisation of clinical slots, biomarker
    vectors (per region and field, on the transformed scale) and auxiliary targets, the CT
    z-normalisation per window, and the fill value for missing scan intervals.
    """

    cuts: list[float]
    clinical_mean: list[float]
    clinical_sd: list[float]
    q_mean: dict[str, list[float]]
    q_sd: dict[str, list[float]]
    aux_names: list[str]
    aux_mean: list[float]
    aux_sd: list[float]
    ct_mean: dict[str, float]
    ct_sd: dict[str, float]
    dt_fill: float
    n_train: int = 0
    train_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FoldStatistics":
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    @property
    def n_intervals(self) -> int:
        return len(self.cuts) - 1


# --------------------------------------------------------------------------- dataset
class LandmarkDataset(Dataset):
    """Patients of one fold role as model samples (see :mod:`lmdsurv.models.batch`).

    Args:
        cohort: canonical cohort table from :func:`load_cohort`.
        splits: fold assignment built from the same cohort.
        fold: outer fold index or ``"hb"`` (training on all development patients, honest-broker
            partition as test role).
        role: ``"train"``, ``"val"`` or ``"test"``.
        config: :class:`DataConfig` or a mapping.
        stats: fold statistics; fitted on the training role of ``fold`` when ``None``. Pass the
            training dataset's ``stats`` to validation and test datasets.
        store: shared :class:`CropStore` (created when ``None``).
        paths: workspace paths (default :func:`lmdsurv.config.get_paths`).
    """

    def __init__(self, cohort: pd.DataFrame, splits: Splits, fold: int | str, role: str,
                 config: DataConfig | Mapping | None = None, *, stats: FoldStatistics | None = None,
                 store: CropStore | None = None, paths: Paths | None = None) -> None:
        super().__init__()
        self.cfg = config if isinstance(config, DataConfig) else DataConfig.from_mapping(config)
        self.paths = paths or get_paths()
        self.fold = fold
        self.role = role
        self.regions = self.cfg.regions
        self.store = store or CropStore(self.paths, self.cfg, FeatureTables.load(self.paths, self.cfg))
        self.tables = self.store.tables
        by_id = cohort.set_index("patient_id", drop=False)
        ids = fold_patient_ids(splits, fold, role, self.cfg.inner_val_fold)
        missing = [p for p in ids if p not in by_id.index]
        if missing:
            raise KeyError(f"{len(missing)} {role} patients of fold {fold} are not in the cohort table "
                           f"(e.g. {missing[:3]}); the splits were built for a different cohort")
        self.frame = by_id.loc[ids].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"fold {fold} role {role} has no patients")
        self.patient_ids: list[str] = self.frame["patient_id"].tolist()
        self.cases: list[int] = [int(c) for c in self.frame["case"]]
        self.time = self.frame["time"].to_numpy(dtype=float)
        self.event = self.frame["event"].to_numpy(dtype=float)
        self.entry = self.frame["entry"].to_numpy(dtype=float)
        self.partition = self.frame["partition"].tolist()
        self.ipcw_weight: np.ndarray | None = None
        dt_raw = self._raw_dt()
        clin_raw, clin_missing = self._raw_clinical()
        aux_raw = self._raw_aux()
        if stats is None:
            if role != "train":
                train = LandmarkDataset(cohort, splits, fold, "train", self.cfg, store=self.store, paths=self.paths)
                stats = train.stats
            else:
                stats = self._fit_stats(dt_raw, clin_raw, clin_missing, aux_raw)
        self.stats = stats
        self.cuts = np.asarray(stats.cuts, dtype=float)
        self.interval, _ = discretize(self.time, self.event, self.cuts)
        self.dt = np.where(np.isfinite(dt_raw), dt_raw, stats.dt_fill)
        self.clinical = _standardise(clin_raw, np.asarray(stats.clinical_mean), np.asarray(stats.clinical_sd))
        self.clinical = np.where(clin_missing, 0.0, self.clinical).astype(np.float32)
        self.clinical_missing = clin_missing
        aux_ok = np.isfinite(aux_raw)
        self.aux_target = np.where(aux_ok, _standardise(aux_raw, np.asarray(stats.aux_mean),
                                                        np.asarray(stats.aux_sd)), 0.0).astype(np.float32)
        self.aux_mask = aux_ok
        self._q_mean = {r: np.asarray(v, dtype=float) for r, v in stats.q_mean.items()}
        self._q_sd = {r: np.asarray(v, dtype=float) for r, v in stats.q_sd.items()}
        logger.info("fold %s %s: %d patients, %d events", fold, role, len(self), int(self.event.sum()))

    # ------------------------------------------------------------------ raw inputs
    def _raw_dt(self) -> np.ndarray:
        dt = self.frame["dt"].to_numpy(dtype=float).copy()
        clin = self.tables.clinical
        if clin is not None and "scan_interval_days" in clin.columns:
            fallback = clin["scan_interval_days"].reindex(self.cases).to_numpy(dtype=float)
            dt = np.where(np.isfinite(dt), dt, fallback)
        return dt

    def _raw_clinical(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw clinical inputs ``[n, n_clinical]`` and their missingness indicators.
        """
        names = self.cfg.clinical_names()
        n, s = len(self.cases), len(names)
        values = np.full((n, s), np.nan)
        missing = np.ones((n, s), dtype=bool)
        clin = self.tables.clinical
        if clin is None:
            logger.warning("no clinical table; all clinical slots are missing")
        else:
            rows = clin.reindex(self.cases)
            for j, slot in enumerate(CLINICAL_SLOTS):
                if slot not in rows.columns:
                    continue
                v = pd.to_numeric(rows[slot], errors="coerce").to_numpy(dtype=float)
                miss = ~np.isfinite(v)
                flag = f"{slot}_missing"
                if flag in rows.columns:
                    miss |= rows[flag].fillna(1).astype(float).to_numpy() > 0
                values[:, j] = np.where(miss, np.nan, v)
                missing[:, j] = miss
        return values, missing

    def _raw_aux(self) -> np.ndarray:
        """Auxiliary targets on the ``log1p`` scale (changes as differences of ``log1p`` values)."""
        names = self.cfg.aux_names()
        out = np.full((len(self.cases), len(names)), np.nan)
        for i, case in enumerate(self.cases):
            per_visit: dict[str, dict[str, float]] = {}
            for visit in VISITS:
                vals = self._visit_burden(case, visit)
                per_visit[visit] = {q: np.log1p(max(vals[q], 0.0)) if math.isfinite(vals[q]) else np.nan
                                    for q in self.cfg.aux_quantities}
            for j, name in enumerate(names):
                q, kind = name.rsplit("_", 1)
                if kind == "change":
                    out[i, j] = per_visit[VISITS[1]][q] - per_visit[VISITS[0]][q]
                else:
                    out[i, j] = per_visit[kind][q]
        return out

    def _visit_burden(self, case: int, visit: str) -> dict[str, float]:
        lon = self.tables.longitudinal
        vals = {q: np.nan for q in self.cfg.aux_quantities}
        if lon is not None and case in lon.index:
            row = lon.loc[case]
            for q in self.cfg.aux_quantities:
                col = f"{visit}_{q}"
                if col in row.index and pd.notna(row[col]):
                    vals[q] = float(row[col])
        row = self.tables.visit_row("biomarkers", case, visit)
        if row is not None:
            for q in self.cfg.aux_quantities:
                if not math.isfinite(vals[q]) and q in row.index and pd.notna(row[q]):
                    vals[q] = float(row[q])
        return vals

    # ------------------------------------------------------------------ statistics
    def _fit_stats(self, dt_raw: np.ndarray, clin_raw: np.ndarray, clin_missing: np.ndarray,
                   aux_raw: np.ndarray) -> FoldStatistics:
        t0 = time.time()
        cuts = make_interval_grid(self.time, self.event, n_intervals=self.cfg.n_intervals,
                                  forced_horizons=self.cfg.forced_horizons)
        clin_mean, clin_sd = _mean_sd(np.where(clin_missing, np.nan, clin_raw))
        aux_mean, aux_sd = _mean_sd(aux_raw)
        self.store.preload(self.cases)
        q_mean: dict[str, list[float]] = {}
        q_sd: dict[str, list[float]] = {}
        for region in self.regions:
            rows = []
            for case in self.cases:
                for visit in VISITS:
                    observed, raw = self.store.q_raw(case, visit, region)
                    if observed and raw is not None and raw.size:
                        rows.append(transform_q(region, raw).reshape(-1, raw.shape[-1]))
            mat = np.concatenate(rows, 0) if rows else np.full((1, len(Q_FIELDS[region])), np.nan)
            mean, sd = _mean_sd(mat)
            q_mean[region], q_sd[region] = mean.tolist(), sd.tolist()
        ct_mean, ct_sd = self._ct_moments()
        finite_dt = dt_raw[np.isfinite(dt_raw)]
        dt_fill = float(np.median(finite_dt)) if finite_dt.size else 150.0
        stats = FoldStatistics(
            cuts=[float(c) for c in cuts], clinical_mean=clin_mean.tolist(), clinical_sd=clin_sd.tolist(),
            q_mean=q_mean, q_sd=q_sd, aux_names=self.cfg.aux_names(), aux_mean=aux_mean.tolist(),
            aux_sd=aux_sd.tolist(), ct_mean=ct_mean, ct_sd=ct_sd, dt_fill=dt_fill,
            n_train=len(self.cases), train_ids=list(self.patient_ids),
        )
        logger.info("fold %s statistics from %d training patients in %.1f s; %d intervals, CT soft %.0f+-%.0f HU",
                    self.fold, len(self.cases), time.time() - t0, stats.n_intervals,
                    ct_mean.get("soft", 0.0), ct_sd.get("soft", 1.0))
        return stats

    def _ct_moments(self) -> tuple[dict[str, float], dict[str, float]]:
        acc = {w: [0.0, 0.0, 0] for w in ("soft", "lung")}
        rng = np.random.default_rng(0)
        cases = list(self.cases)
        if len(cases) > self.cfg.ct_stats_max_patients:
            cases = sorted(rng.choice(cases, self.cfg.ct_stats_max_patients, replace=False).tolist())
        for case in cases:
            for visit in VISITS:
                for region in self.regions:
                    rec = self.store.get(case, visit, region)
                    if not rec.observed or rec.ct is None or rec.ct.size == 0:
                        continue
                    sub = rec.ct[..., ::2, ::2, ::2].astype(np.float64)
                    a = acc[ct_window(region)]
                    a[0] += float(sub.sum())
                    a[1] += float(np.square(sub).sum())
                    a[2] += int(sub.size)
        defaults = {"soft": (-400.0, 500.0), "lung": (-600.0, 450.0)}
        mean: dict[str, float] = {}
        sd: dict[str, float] = {}
        for w, (s, ss, n) in acc.items():
            if n == 0:
                mean[w], sd[w] = defaults[w]
                continue
            m = s / n
            mean[w] = m
            sd[w] = math.sqrt(max(ss / n - m * m, 1.0))
        return mean, sd

    # ------------------------------------------------------------------ dataset protocol
    def __len__(self) -> int:
        return len(self.cases)

    @property
    def q_dim(self) -> int:
        """Length of each region-specific biomarker vector."""
        return Q_DIM

    @property
    def n_clinical(self) -> int:
        """Number of clinical input columns."""
        return len(self.cfg.clinical_names())

    @property
    def clinical_names(self) -> tuple[str, ...]:
        """Names of the clinical input columns (``batch["clinical"]`` order)."""
        return self.cfg.clinical_names()

    @property
    def aux_dim(self) -> int:
        return len(self.stats.aux_names)

    def preload(self) -> None:
        """Load all crops of this dataset into the shared cache (when caching is enabled)."""
        self.store.preload(self.cases)

    def set_ipcw_weights(self, horizon: float | None = None) -> None:
        """Attach inverse-probability-of-censoring training weights (``ipcw_weight``)."""
        self.ipcw_weight = ipcw_training_weights(self.time, self.event, horizon=horizon).astype(np.float32)

    def _q_tensor(self, region: str, raw: np.ndarray | None) -> np.ndarray:
        n_fields = len(Q_FIELDS[region])
        lead = () if raw is None or raw.ndim == 1 else (raw.shape[0],)
        out = np.zeros((*lead, self.q_dim), dtype=np.float32)
        if raw is None or raw.size == 0:
            return out
        z = _standardise(transform_q(region, raw), self._q_mean[region], self._q_sd[region])
        out[..., :n_fields] = z
        return out

    def _region_sample(self, case: int, region: str) -> dict[str, torch.Tensor]:
        size = crop_size(region, self.cfg)
        window = ct_window(region)
        ct_mean, ct_sd = self.stats.ct_mean[window], self.stats.ct_sd[window]
        recs = [self.store.get(case, v, region) for v in VISITS]
        observed = torch.tensor([r.observed for r in recs], dtype=torch.bool)
        out = {f"{region}/observed": observed,
               f"{region}/region_id": torch.tensor(REGIONS.index(region), dtype=torch.long)}
        lesion = region == LESION
        n = max([r.n_instances for r in recs if r.observed] + [0]) if lesion else 0
        lead = (len(VISITS), n) if lesion else (len(VISITS),)
        dtype = torch.float16 if self.cfg.image_dtype == "float16" else torch.float32
        pet = torch.zeros((*lead, 1, size, size, size), dtype=dtype)
        ct = torch.zeros_like(pet)
        mask = torch.zeros_like(pet)
        q = torch.zeros((*lead, self.q_dim))
        valid = torch.zeros(lead, dtype=torch.bool)
        for v, r in enumerate(recs):
            k = r.n_instances
            if not r.observed or (lesion and k == 0):
                continue
            idx = (v, slice(0, k)) if lesion else (v,)
            pet[idx][..., 0, :, :, :].copy_(torch.from_numpy(r.pet))
            ct[idx][..., 0, :, :, :].copy_((torch.from_numpy(r.ct).float() - ct_mean) / ct_sd)
            mask[idx][..., 0, :, :, :].copy_(torch.from_numpy(r.mask))
            q[idx] = torch.from_numpy(self._q_tensor(region, r.q_raw))
            if lesion:
                valid[v, :k] = True
        if self.cfg.pet_scale != 1.0:
            pet.div_(self.cfg.pet_scale)
        out.update({f"{region}/pet": pet, f"{region}/ct": ct, f"{region}/mask": mask, f"{region}/q": q})
        if lesion:
            out[f"{region}/instance_valid"] = valid
        return out

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        case = self.cases[i]
        sample: dict[str, torch.Tensor] = {}
        for region in self.regions:
            sample.update(self._region_sample(case, region))
        sample.update({
            "dt": torch.tensor(float(self.dt[i]), dtype=torch.float32),
            "clinical": torch.from_numpy(self.clinical[i]),
            "clinical_missing": torch.from_numpy(self.clinical_missing[i]),
            "interval": torch.tensor(int(self.interval[i]), dtype=torch.long),
            "event": torch.tensor(float(self.event[i]), dtype=torch.float32),
            "time": torch.tensor(float(self.time[i]), dtype=torch.float32),
            "entry": torch.tensor(float(self.entry[i]), dtype=torch.float32),
            "aux_target": torch.from_numpy(self.aux_target[i]),
            "aux_mask": torch.from_numpy(self.aux_mask[i]),
            "index": torch.tensor(i, dtype=torch.long),
            "ipcw_weight": torch.tensor(float(self.ipcw_weight[i]) if self.ipcw_weight is not None else 1.0,
                                        dtype=torch.float32),
        })
        return sample


IMAGE_FIELDS = ("pet", "ct", "mask")


def prepare_batch(batch: Mapping[str, Any], device: torch.device | str,
                  non_blocking: bool = True) -> dict[str, Any]:
    """Move a collated batch to ``device`` and cast image tensors to float32.

    Datasets emit image tensors in ``DataConfig.image_dtype`` (float16 by default, which halves
    host-to-device traffic); models expect float32 images.
    """
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            out[key] = value
            continue
        value = value.to(device, non_blocking=non_blocking)
        if key.rsplit("/", 1)[-1] in IMAGE_FIELDS and value.is_floating_point():
            value = value.float()
        out[key] = value
    return out


# --------------------------------------------------------------------------- synthetic workspace
def make_synthetic_workspace(root: Path | str, n_development: int = 40, n_honest_broker: int = 12,
                             organ_size: int = 16, lesion_size: int = 12, seed: int = 0,
                             write_cohort_table: bool = True,
                             n_non_primary: int = 0) -> Paths:
    """Create a small workspace for tests in an empty or new directory.

    Writes clinical, endpoint and (optionally) cohort tables, quantitative features and
    region crops for both visits. Residual survival depends on the post-treatment tumour
    burden so that models can learn a signal. Edge cases: some patients without residual
    lesion at the post-treatment scan, some without a heart crop, and missing clinical slots.

    ``n_non_primary > 0`` adds that many baseline-eligible development (``sample``-partition)
    patients outside the primary cohort, as used by ``data.baseline_aux``
    (:mod:`lmdsurv.train.pretreatment`): case numbers after the primary patients, a
    pretreatment visit only (crops and feature-table rows; no post-treatment scan, landmark or
    longitudinal row), clinical and endpoint rows, and overall survival from the pretreatment
    scan that depends on the pretreatment tumour burden. The cohort table then also carries the
    baseline-cohort columns ``baseline_eligible``, ``os_days``, ``os_event`` and ``pre_day`` for
    every patient (all patients are baseline-eligible) and ``primary_cohort`` false for the
    added patients. They are drawn from a separate random stream, so the primary patients are
    identical to those of ``n_non_primary = 0``, whose output is unchanged.
    """
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Synthetic data requires a new or empty workspace: {root}")
    paths = Paths(workspace=root).ensure()
    rng = np.random.default_rng(seed)
    n = n_development + n_honest_broker
    cases = np.arange(1, n + 1)
    pids = [f"{PATIENT_PREFIX}{c:03d}" for c in cases]
    clinical_ids = [f"{PATIENT_PREFIX}{c}" for c in cases]
    partition = np.array(["sample"] * n_development + ["honest_broker"] * n_honest_broker)
    rng.shuffle(partition)
    severity = rng.normal(size=n)
    no_residual = rng.random(n) < 0.15
    dt = np.round(rng.uniform(90, 240, n))
    post_day = 10.0 + dt
    rate = math.log(2.0) / 500.0 * np.exp(0.9 * severity - 0.6 * no_residual)
    t_event = rng.exponential(1.0 / rate)
    t_cens = rng.uniform(150, 1900, n)
    residual = np.maximum(np.minimum(t_event, t_cens), 1.0).round()
    event = (t_event <= t_cens).astype(int)

    clinical = pd.DataFrame({"patient_id": clinical_ids, "cn": cases, "partition": partition})
    for slot in CLINICAL_SLOTS:
        v = rng.normal(size=n)
        if slot == "scan_interval_days":
            v = dt.copy()
        miss = rng.random(n) < (1.0 if slot == "smoking" else 0.1)
        clinical[slot] = np.where(miss, np.nan, v)
        clinical[f"{slot}_missing"] = miss.astype(np.int8)
    clinical["post_pet_day"] = post_day
    clinical["pre_pet_day"] = 10.0
    endpoints = pd.DataFrame({"patient_id": clinical_ids, "cn": cases, "partition": partition,
                              "os_days": post_day + residual, "os_event": event})
    cohort = pd.DataFrame({"patient_id": clinical_ids, "partition": partition, "residual_time_days": residual,
                           "residual_event": event, "landmark_day": post_day, "scan_interval_days": dt,
                           "primary_cohort": True})

    # baseline-eligible development patients outside the primary cohort (pretreatment visit only)
    n_x = int(n_non_primary)
    if n_x < 0:
        raise ValueError("n_non_primary must be non-negative")
    x_rng = np.random.default_rng([seed, 1])  # separate stream: the primary patients do not change
    x_cases = np.arange(n + 1, n + n_x + 1)
    x_pids = [f"{PATIENT_PREFIX}{c:03d}" for c in x_cases]
    x_ids = [f"{PATIENT_PREFIX}{c}" for c in x_cases]
    x_severity = x_rng.normal(size=n_x)
    if n_x:
        x_rate = math.log(2.0) / 500.0 * np.exp(0.9 * x_severity)
        x_event_t = x_rng.exponential(1.0 / x_rate)
        x_cens_t = x_rng.uniform(150, 1900, n_x)
        x_time = np.maximum(np.minimum(x_event_t, x_cens_t), 1.0).round()  # from the pretreatment scan
        x_event = (x_event_t <= x_cens_t).astype(int)
        x_clinical = pd.DataFrame({"patient_id": x_ids, "cn": x_cases, "partition": "sample"})
        for slot in CLINICAL_SLOTS:
            v = x_rng.normal(size=n_x)
            miss = x_rng.random(n_x) < (1.0 if slot in ("smoking", "scan_interval_days") else 0.1)
            x_clinical[slot] = np.where(miss, np.nan, v)
            x_clinical[f"{slot}_missing"] = miss.astype(np.int8)
        x_clinical["post_pet_day"] = np.nan
        x_clinical["pre_pet_day"] = 10.0
        clinical = pd.concat([clinical, x_clinical], ignore_index=True)
        endpoints = pd.concat([endpoints, pd.DataFrame({"patient_id": x_ids, "cn": x_cases, "partition": "sample",
                                                        "os_days": 10.0 + x_time, "os_event": x_event})],
                              ignore_index=True)
        cohort = pd.concat([cohort, pd.DataFrame({"patient_id": x_ids, "partition": "sample",
                                                  "residual_time_days": np.nan, "residual_event": np.nan,
                                                  "landmark_day": np.nan, "scan_interval_days": np.nan,
                                                  "primary_cohort": False})], ignore_index=True)
        ends = endpoints.set_index("patient_id")
        cohort["baseline_eligible"] = True
        cohort["os_days"] = ends.loc[cohort["patient_id"], "os_days"].to_numpy(dtype=float)
        cohort["os_event"] = ends.loc[cohort["patient_id"], "os_event"].to_numpy(dtype=float)
        cohort["pre_day"] = 10.0
    clinical.to_parquet(paths.derived / "clinical.parquet", index=False)
    endpoints.to_parquet(paths.derived / "endpoints.parquet", index=False)
    if write_cohort_table:
        cohort.to_parquet(paths.derived / "cohort.parquet", index=False)

    bio_rows, lesion_rows, organ_rows = [], [], []
    spacing = np.array([CROP_SPACING_MM] * 3)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    s_o, s_l = organ_size, lesion_size
    zz, yy, xx = np.meshgrid(*[np.arange(s_o)] * 3, indexing="ij")
    zl, yl, xl = np.meshgrid(*[np.arange(s_l)] * 3, indexing="ij")

    def write_patient(i: int, pid: str, severity_i: float, no_res_i: bool, visits: Sequence[str],
                      rng: np.random.Generator) -> None:
        """Crops and feature-table rows of patient ``i`` for ``visits``."""
        for visit in visits:
            v = VISITS.index(visit)
            vdir = paths.crops / pid / visit
            vdir.mkdir(parents=True, exist_ok=True)
            residual_visit = v == 1 and no_res_i
            level = max(0.5, 3.0 + 1.5 * severity_i) * (1.6 if v == 0 else 1.0)
            n_les = 0 if residual_visit else int(rng.integers(1, 4))
            les_pet, les_ct, les_mask, les_bio = [], [], [], []
            for k in range(n_les):
                r = rng.uniform(1.5, s_l / 3)
                m = ((zl - s_l / 2) ** 2 + (yl - s_l / 2) ** 2 + (xl - s_l / 2) ** 2) <= r ** 2
                pet = (rng.random((s_l,) * 3) * 0.5 + 1.0 + m * level * rng.uniform(0.7, 1.3)).astype(np.float32)
                ct = np.where(m, 40.0, -700.0).astype(np.float32) + rng.normal(0, 20, (s_l,) * 3).astype(np.float32)
                vals = pet[m]
                mtv = float(m.sum()) * voxel_ml
                bio = {"suvmax": float(vals.max()), "suvpeak": float(np.sort(vals)[-8:].mean()),
                       "suvmean": float(vals.mean()), "mtv_ml": mtv, "tlg": mtv * float(vals.mean())}
                les_pet.append(pet)
                les_ct.append(ct)
                les_mask.append(m.astype(np.uint8))
                les_bio.append(bio)
                lesion_rows.append({"patient_id": pid, "visit": visit, "lesion_label": k + 1, **bio})
            stack = (lambda xs, dtype: np.stack(xs).astype(dtype) if xs
                     else np.zeros((0, s_l, s_l, s_l), dtype=dtype))
            np.savez(vdir / "lesion.npz", pet=stack(les_pet, np.float32), ct=stack(les_ct, np.float32),
                     mask=stack(les_mask, np.uint8), observed=np.array(True), spacing=spacing,
                     **{f: np.array([b[f] for b in les_bio], dtype=np.float32)
                        for f in ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg")})
            agg = {"lesion_count": float(n_les),
                   "suvmax_max": max([b["suvmax"] for b in les_bio], default=0.0),
                   "suvpeak_max": max([b["suvpeak"] for b in les_bio], default=0.0),
                   "mtv_sum": sum(b["mtv_ml"] for b in les_bio), "tlg_sum": sum(b["tlg"] for b in les_bio)}
            agg["suvmean_union"] = agg["tlg_sum"] / agg["mtv_sum"] if agg["mtv_sum"] > 0 else 0.0
            bio_rows.append({"patient_id": pid, "visit": visit, "observed": True, "perturbation": "none", **agg})
            organ_row: dict[str, Any] = {"patient_id": pid, "visit": visit}
            for region in REGIONS[1:]:
                if region == "heart" and i % 9 == 4:
                    continue
                centre = rng.uniform(0.4, 0.6, 3) * s_o
                radius = s_o * (0.45 if region == "thorax" else 0.3)
                m = ((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2) <= radius ** 2
                if region == TUMOUR_BURDEN and n_les == 0:
                    m[:] = False
                base = 0.6 if region.startswith("lung") else 1.8
                uptake = level if region == TUMOUR_BURDEN else base
                pet = (rng.random((s_o,) * 3) * 0.4 + base * 0.5 + m * uptake).astype(np.float32)
                ct = np.where(m, -750.0 if region.startswith("lung") else 35.0, -950.0).astype(np.float32)
                ct += rng.normal(0, 25, ct.shape).astype(np.float32)
                arrays = {"pet": pet, "ct": np.clip(ct, *CT_SOFT_TISSUE_WINDOW), "mask": m.astype(np.uint8),
                          "observed": np.array(True), "spacing": spacing,
                          "origin": np.zeros(3), "bbox": np.array([0, s_o, 0, s_o, 0, s_o])}
                if region in LUNG_REGIONS:
                    arrays["ct_lung"] = np.clip(ct, *CT_LUNG_WINDOW)
                np.savez(vdir / f"{region}.npz", **arrays)
                if region in ORGAN_CONTEXT_REGIONS:
                    stats = _region_stats_from_crop(pet, ct, m, spacing)
                    stats["lesion_ml"] = 0.0
                    organ_row.update({f"{region}_{k}": val for k, val in stats.items()})
            organ_rows.append(organ_row)

    for i, pid in enumerate(pids):
        write_patient(i, pid, severity[i], bool(no_residual[i]), VISITS, rng)
    for j, pid in enumerate(x_pids):
        write_patient(n + j, pid, x_severity[j], False, VISITS[:1], x_rng)
    bio = pd.DataFrame(bio_rows)
    bio.to_parquet(paths.features / "biomarkers.parquet", index=False)
    pd.DataFrame(lesion_rows).to_parquet(paths.features / "biomarkers_lesions.parquet", index=False)
    pd.DataFrame(organ_rows).to_parquet(paths.features / "organ_context.parquet", index=False)
    pre = bio[bio["visit"] == "pre"].set_index("patient_id")
    post = bio[bio["visit"] == "post"].set_index("patient_id")
    lon = pd.DataFrame({"dt_days": pd.Series(dt, index=pids)})
    for q in ("suvpeak_max", "mtv_sum", "tlg_sum", "suvmax_max", "lesion_count"):
        lon[f"pre_{q}"] = pre[q]
        lon[f"post_{q}"] = post[q]
        lon[f"delta_{q}"] = post[q] - pre[q]
        lon[f"pct_{q}"] = 100.0 * (post[q] - pre[q]) / (pre[q].abs() + 1e-6)
    lon["residual_burden_index"] = np.log1p(post["tlg_sum"]) / np.log1p(pre["tlg_sum"]).where(pre["tlg_sum"] > 0)
    lon.rename_axis("patient_id").reset_index().to_parquet(paths.features / "longitudinal.parquet", index=False)
    logger.info("synthetic workspace with %d patients written to %s", n, root)
    return paths


__all__ = [
    "AUX_KINDS", "AUX_QUANTITIES", "CropRecord", "CropStore", "DataConfig", "FeatureTables", "FoldStatistics",
    "LandmarkDataset", "Q_DIM", "prepare_batch", "Q_FIELDS", "ROLES", "case_of", "center_fit", "crop_directory_index",
    "crop_size", "ct_window", "fold_patient_ids", "load_cohort", "make_synthetic_workspace", "read_crop",
    "transform_q",
]
