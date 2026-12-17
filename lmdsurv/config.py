"""Paths and constants shared across the LMD-Surv code base."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

VISITS = ("pre", "post")

# Temporal-region identifiers used by the anatomical attention layer.
REGIONS = (
    "lesion",          # per-instance malignant lesion crops, attention-pooled within a visit
    "tumour_burden",   # one crop covering the union of lesion masks
    "lung_ipsi",
    "lung_contra",
    "heart",
    "mediastinum",
    "thorax",          # global thoracic crop
)

ORGAN_MASKS = ("lung_left", "lung_right", "heart", "mediastinum", "body")

# Ordered clinical slots; each slot is paired with a missingness indicator.
CLINICAL_SLOTS = (
    "age",
    "sex",
    "race",
    "ethnicity",
    "smoking",
    "ecog",
    "clinical_stage",
    "histology",
    "chemo_completed",
    "rt_commenced",
    "rt_fractions",
    "rt_dose_gy",
    "rt_duration_days",
    "scan_interval_days",
)

# Deep-learning input geometry (isotropic millimetres, cubic voxels).
CROP_SPACING_MM = 2.0
CROP_SIZE_ORGAN = 64
CROP_SIZE_LESION = 48

# PET / CT intensity handling for deep-learning inputs.
PET_SUV_CLIP_MIN = 30.0          # clip at max(99.5th percentile within body, this value)
CT_SOFT_TISSUE_WINDOW = (-1000.0, 1000.0)
CT_LUNG_WINDOW = (-1200.0, 400.0)

# Discrete-time survival grid.
N_INTERVALS = 12
FORCED_HORIZONS_DAYS = (365.25, 730.5)

# Resampling.
N_OUTER_FOLDS = 10
N_INNER_FOLDS = 5
DEFAULT_SEED = 2024

PATIENT_PREFIX = "ACRIN-NSCLC-FDG-PET-"


def patient_id_from_case(cn: int | str) -> str:
    """Imaging patient identifier for a trial case number (three-digit, zero-padded suffix)."""
    return f"{PATIENT_PREFIX}{int(cn):03d}"


def case_from_patient_id(patient_id: str) -> int:
    """Trial case number for an imaging patient identifier (accepts padded or unpadded suffixes)."""
    return int(str(patient_id).rsplit("-", 1)[-1])


def normalize_patient_id(patient_id: str) -> str:
    """Canonical zero-padded imaging identifier for any accepted spelling."""
    return patient_id_from_case(case_from_patient_id(patient_id))


@dataclass(frozen=True)
class Paths:
    """All on-disk locations used by the pipeline."""

    workspace: Path = field(default_factory=lambda: Path(os.environ.get("LMDSURV_WORKSPACE") or (Path.cwd() / "workspace")).expanduser().resolve())

    @property
    def data(self) -> Path:
        return self.workspace / "data"

    @property
    def dicom(self) -> Path:
        return self.data / "tcia" / "dicom"

    @property
    def series_index(self) -> Path:
        return self.data / "tcia" / "meta" / "series_index.json"

    @property
    def download_state(self) -> Path:
        return self.data / "tcia" / "download_state.json"

    @property
    def manifest_digest(self) -> Path:
        return self.data / "clinical" / "ACRIN-6668-NSCLC-FDG-PET-FEB-04-2020-manifes-nbia-digest.xlsx"

    @property
    def forms_sample(self) -> Path:
        return self.data / "clinical" / "set1" / "forms"

    @property
    def forms_honest_broker(self) -> Path:
        return self.data / "clinical" / "set2" / "forms"

    @property
    def derived(self) -> Path:
        return self.data / "derived"

    @property
    def nifti(self) -> Path:
        return self.data / "nifti"

    @property
    def masks(self) -> Path:
        return self.data / "masks"

    @property
    def crops(self) -> Path:
        return self.data / "crops"

    @property
    def features(self) -> Path:
        return self.data / "features"

    @property
    def qc(self) -> Path:
        return self.data / "qc"

    @property
    def runs(self) -> Path:
        return self.workspace / "runs"

    @property
    def status(self) -> Path:
        return self.workspace / "status"

    @property
    def logs(self) -> Path:
        return self.workspace / "logs"

    def ensure(self) -> "Paths":
        for p in (self.derived, self.nifti, self.masks, self.crops, self.features, self.qc,
                  self.runs, self.status, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        return self


_PATHS: Paths | None = None


def get_paths() -> Paths:
    """Process-wide path configuration (directories are created on first use)."""
    global _PATHS
    if _PATHS is None:
        _PATHS = Paths().ensure()
    return _PATHS
