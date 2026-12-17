"""Extra-tumoral thoracic organ context per visit and its longitudinal change.

For every visit and organ mask (``lung_left``, ``lung_right``, ``heart``,
``mediastinum``; on the PET grid) the following are measured on organ voxels that are
not part of the lesion union:

==================  =====================================================
``suvmean``         mean SUV
``suvmax``          maximum SUV
``suvp95``          95th percentile of SUV
``volume_ml``       organ volume (ml)
``hu_mean``         mean CT attenuation (HU) of the PET-grid CT
``frac_suv_gt2p5``  fraction of voxels with SUV > 2.5
``frac_suv_gt1p5``  fraction of voxels with SUV > 1.5
``lesion_ml``       lesion volume inside the organ mask (used for laterality)
==================  =====================================================

Lungs are re-expressed relative to the tumour as ``lung_ipsi`` / ``lung_contra`` with the
same rule as the lung crops (:func:`lmdsurv.data.crops.ipsilateral_side`): the side of the
pretreatment primary lesion (largest TLG, ``patient_level.primary_side`` of the visit's
``segmentation.json``), else the side of the post-treatment primary lesion, else the right
lung by convention. The side is held fixed across visits and recorded per row as
``ipsi_side`` / ``ipsi_rule``; ``ipsi_by_convention`` flags the last case. ``lesion_ml`` and
``lesion_side_left`` are descriptive only and do not decide the side.

The **12 organ-context measurements** used for modelling (:data:`CORE_MEASUREMENTS`) are
mean SUV, 95th-percentile SUV and mean HU for each of ipsilateral lung, contralateral lung,
heart and mediastinum: uptake level and its upper tail capture diffuse inflammatory or
treatment-related FDG uptake, and attenuation captures parenchymal and structural change.
All other measurements are kept in the table for descriptive analyses.

CLI::

    python -m lmdsurv.features.organ_context [--patients ID ...] [--workers 2] [--force]
"""
from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..config import Paths, get_paths
from ..data.crops import patient_ipsilateral_side
from . import (
    VisitInputs,
    configure_logging,
    discover_visits,
    image_to_array,
    read_meta,
    run_cached_jobs,
    scanner_label,
    table_path,
    write_parquet_atomic,
)

log = logging.getLogger("lmdsurv.features.organ_context")

CONTEXT_ORGANS = ("lung_left", "lung_right", "heart", "mediastinum")
CONTEXT_REGIONS = ("lung_ipsi", "lung_contra", "heart", "mediastinum")
MEASUREMENTS = ("suvmean", "suvmax", "suvp95", "volume_ml", "hu_mean", "frac_suv_gt2p5",
                "frac_suv_gt1p5", "lesion_ml")
CORE_STATS = ("suvmean", "suvp95", "hu_mean")
#: The 12 organ-context measurements used as model features.
CORE_MEASUREMENTS = tuple(f"{r}_{s}" for r in CONTEXT_REGIONS for s in CORE_STATS)


def organ_measurements(suv: np.ndarray, organ: np.ndarray, lesion_union: np.ndarray,
                       voxel_ml: float, ct: np.ndarray | None = None) -> dict[str, float]:
    """Measurements for one organ mask; NaN values when the organ mask is empty."""
    lesion_ml = float(np.count_nonzero(organ & lesion_union)) * voxel_ml
    region = organ & ~lesion_union
    n = int(region.sum())
    if n == 0:
        out = {m: float("nan") for m in MEASUREMENTS}
        out["volume_ml"] = 0.0
        out["lesion_ml"] = lesion_ml
        return out
    v = suv[region].astype(np.float64)
    return {
        "suvmean": float(v.mean()),
        "suvmax": float(v.max()),
        "suvp95": float(np.percentile(v, 95)),
        "volume_ml": n * voxel_ml,
        "hu_mean": float(ct[region].astype(np.float64).mean()) if ct is not None else float("nan"),
        "frac_suv_gt2p5": float((v > 2.5).mean()),
        "frac_suv_gt1p5": float((v > 1.5).mean()),
        "lesion_ml": lesion_ml,
    }


def compute_visit_context(suv: np.ndarray, organs: dict[str, np.ndarray | None],
                          lesions: np.ndarray | None, spacing_zyx: Sequence[float],
                          ct: np.ndarray | None = None) -> dict[str, Any]:
    """Organ measurements for one visit from arrays (organ value ``None`` = mask missing)."""
    suv = np.nan_to_num(np.asarray(suv, dtype=np.float32), nan=0.0)
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    union = (lesions > 0) if lesions is not None else np.zeros(suv.shape, dtype=bool)
    row: dict[str, Any] = {}
    for name in CONTEXT_ORGANS:
        mask = organs.get(name)
        row[f"{name}_available"] = mask is not None
        if mask is None:
            vals = {m: float("nan") for m in MEASUREMENTS}
        else:
            vals = organ_measurements(suv, mask > 0, union, voxel_ml, ct)
        row.update({f"{name}_{m}": v for m, v in vals.items()})
    if union.any():
        cx = float(np.argwhere(union)[:, 2].mean())
        left = organs.get("lung_left")
        right = organs.get("lung_right")
        if left is not None and right is not None and left.any() and right.any():
            # +1 when the lesion centroid lies on the left-lung side of the midpoint.
            lx = float(np.argwhere(left > 0)[:, 2].mean())
            rx = float(np.argwhere(right > 0)[:, 2].mean())
            mid = 0.5 * (lx + rx)
            row["lesion_side_left"] = float(np.sign(cx - mid) * np.sign(lx - rx))
        else:
            row["lesion_side_left"] = float("nan")
    else:
        row["lesion_side_left"] = float("nan")
    return row


def _visit_worker(job: VisitInputs) -> dict[str, Any]:
    suv, spacing = image_to_array(job.pet)
    organs: dict[str, np.ndarray | None] = {}
    for name in CONTEXT_ORGANS:
        p = job.organ(name)
        if p.exists():
            arr, _ = image_to_array(p, dtype=np.uint8)
            organs[name] = arr if arr.shape == suv.shape else None
            if arr.shape != suv.shape:
                log.warning("%s %s: %s shape mismatch, ignored", job.patient_id, job.visit, name)
        else:
            organs[name] = None
    lesions = None
    if job.lesions.exists():
        lesions, _ = image_to_array(job.lesions, dtype=np.int32)
        if lesions.shape != suv.shape:
            lesions = None
    ct = None
    if job.ct_on_pet.exists():
        ct, _ = image_to_array(job.ct_on_pet)
        if ct.shape != suv.shape:
            ct = None
    row = compute_visit_context(suv, organs, lesions, spacing, ct)
    row.update({"patient_id": job.patient_id, "visit": job.visit,
                "scanner": scanner_label(read_meta(job.meta)),
                "lesion_mask_available": lesions is not None, "ct_available": ct is not None})
    return {"patient_id": job.patient_id, "visit": job.visit, "row": row}


def _inputs(job: VisitInputs) -> list:
    return [job.pet, job.ct_on_pet, job.lesions, *(job.organ(n) for n in CONTEXT_ORGANS)]


def assign_laterality(df: pd.DataFrame, sides: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """Add ``lung_ipsi_*`` / ``lung_contra_*`` columns from per-patient tumour sides.

    ``sides`` maps ``patient_id`` to ``(side, rule)`` as returned by
    :func:`lmdsurv.data.crops.ipsilateral_side`; patients missing from it are assigned the
    right lung by convention. Adds ``ipsi_side``, ``ipsi_rule`` and ``ipsi_by_convention``.
    """
    df = df.copy()
    resolved = {pid: sides.get(pid, ("right", "convention_right")) for pid in df["patient_id"].unique()}
    df["ipsi_side"] = df["patient_id"].map({p: s for p, (s, _) in resolved.items()})
    df["ipsi_rule"] = df["patient_id"].map({p: r for p, (_, r) in resolved.items()})
    df["ipsi_by_convention"] = df["ipsi_rule"] == "convention_right"
    left = df["ipsi_side"] == "left"
    for m in MEASUREMENTS:
        lcol, rcol = f"lung_left_{m}", f"lung_right_{m}"
        df[f"lung_ipsi_{m}"] = np.where(left, df[lcol], df[rcol])
        df[f"lung_contra_{m}"] = np.where(left, df[rcol], df[lcol])
    return df


def organ_longitudinal(df: pd.DataFrame, dt_days: pd.Series, eps: float = 1e-6,
                       measurements: Sequence[str] = CORE_MEASUREMENTS) -> pd.DataFrame:
    """Per-patient pre/post values, absolute change and change per day of organ context."""
    from .biomarkers import longitudinal_change

    if "lung_ipsi_suvmean" not in df.columns:
        raise ValueError("organ-context table has no lung_ipsi_* columns; run assign_laterality first")
    pre = df[df["visit"] == "pre"].set_index("patient_id")
    post = df[df["visit"] == "post"].set_index("patient_id")
    ch = longitudinal_change(pre, post, dt_days, measurements, eps=eps)
    keep = [c for c in ch.columns if not c.startswith("pct_")]
    out = ch[keep].add_prefix("organ_")
    out["organ_ipsi_side"] = df.drop_duplicates("patient_id").set_index("patient_id")["ipsi_side"]
    return out


def extract(paths: Paths, patients: Sequence[str] | None = None, workers: int = 2,
            force: bool = False) -> pd.DataFrame:
    """Compute ``organ_context.parquet`` for every visit that has at least one organ mask."""
    jobs = [v for v in discover_visits(paths, patients)
            if any(v.organ(n).exists() for n in CONTEXT_ORGANS)]
    if not jobs:
        log.info("no visits with organ masks found")
    results = run_cached_jobs("features_organ_context", jobs, _visit_worker,
                              cache_dir=paths.features / "cache" / "organ_context",
                              inputs_of=_inputs, workers=workers, force=force,
                              status_dir=paths.status)
    rows = [r["row"] for r in results if "row" in r]
    cols = ["patient_id", "visit", "scanner", "lesion_mask_available", "ct_available",
            *[f"{o}_available" for o in CONTEXT_ORGANS],
            *[f"{o}_{m}" for o in CONTEXT_ORGANS for m in MEASUREMENTS], "lesion_side_left"]
    df = pd.DataFrame(rows, columns=cols)
    sides = {pid: patient_ipsilateral_side(paths, pid) for pid in sorted(df["patient_id"].unique())}
    df = assign_laterality(df, sides) if len(df) else df.assign(
        ipsi_side=pd.Series(dtype=object), ipsi_rule=pd.Series(dtype=object),
        ipsi_by_convention=pd.Series(dtype=bool),
        **{f"lung_{s}_{m}": pd.Series(dtype=float) for s in ("ipsi", "contra") for m in MEASUREMENTS})
    df = df.sort_values(["patient_id", "visit"], ascending=[True, False]).reset_index(drop=True)
    write_parquet_atomic(df, table_path(paths, "organ_context"))
    log.info("wrote organ_context: %d visit rows", len(df))
    return df


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    configure_logging()
    extract(get_paths(), args.patients, args.workers, args.force)


if __name__ == "__main__":
    main()
