"""Conventional PET biomarkers per lesion, per patient visit and longitudinally.

Per lesion (instance label of ``lesions.nii.gz``):
    ``suvmax``, ``suvpeak`` (mean SUV in a 1-ml sphere whose centre is placed on the
    lesion voxel maximising that mean), ``suvmean``, ``mtv_ml`` and ``tlg`` (MTV x SUVmean).

Per patient visit (lesion-set aggregate):
    lesion count, summed MTV and TLG, maximum SUVmax and SUVpeak across lesions, the
    union SUVmean (summed TLG / summed MTV), largest-lesion and dominant-lesion values and
    lesion-wise means. A valid visit with an empty lesion mask yields observed zeros.

Per patient (longitudinal, ``longitudinal.parquet``):
    for each aggregate quantity ``q``: ``pre_q``, ``post_q``, absolute change
    ``delta_q = q1 - q0``, change per day ``rate_q = (q1 - q0) / max(dt, eps)`` and
    percentage change ``pct_q = 100 (q1 - q0) / (|q0| + eps)`` (only when ``q0`` is
    observed); a residual-burden index and a descriptive metabolic-response label.
    Organ-context measurements are merged when ``organ_context.parquet`` exists.

CLI::

    python -m lmdsurv.features.biomarkers [--stage all|extract|longitudinal]
        [--patients ID ...] [--workers 2] [--perturb none|erode|dilate] [--force]
"""
from __future__ import annotations

import argparse
import functools
import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

from ..config import Paths, get_paths
from . import (
    PERTURBATIONS,
    VisitInputs,
    configure_logging,
    discover_visits,
    image_to_array,
    load_scan_intervals,
    perturb_labels,
    read_meta,
    relabel_instances,
    run_cached_jobs,
    scanner_label,
    table_path,
    write_parquet_atomic,
)

log = logging.getLogger("lmdsurv.features.biomarkers")

#: Radius (mm) of a sphere with a volume of 1 ml.
PEAK_SPHERE_RADIUS_MM = (3.0 * 1000.0 / (4.0 * math.pi)) ** (1.0 / 3.0)

LESION_COLUMNS = ("lesion_label", "n_voxels", "suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg",
                  "centroid_z_mm", "centroid_y_mm", "centroid_x_mm")

#: Patient-visit aggregate quantities (also the quantities used for longitudinal change).
AGGREGATE_FEATURES = (
    "lesion_count",
    "suvmax_max",
    "suvpeak_max",
    "suvmean_union",
    "mtv_sum",
    "tlg_sum",
    "mtv_largest",
    "tlg_largest",
    "dominant_suvmax",
    "dominant_suvpeak",
    "dominant_mtv",
    "dominant_tlg",
    "suvmax_mean",
    "suvpeak_mean",
    "mtv_mean",
    "tlg_mean",
)

#: Descriptive metabolic-response thresholds on the change in maximum SUVpeak.
RESPONSE_REL_THRESHOLD = 30.0
RESPONSE_ABS_THRESHOLD = 0.8


# --------------------------------------------------------------------------- primitives
def sphere_kernel(spacing_zyx: Sequence[float], radius_mm: float = PEAK_SPHERE_RADIUS_MM) -> np.ndarray:
    """Boolean kernel of voxels whose centres lie within ``radius_mm`` of the centre voxel."""
    half = [max(math.floor(radius_mm / s), 0) for s in spacing_zyx]
    grids = np.meshgrid(*[np.arange(-h, h + 1) * s for h, s in zip(half, spacing_zyx)], indexing="ij")
    dist2 = sum(g ** 2 for g in grids)
    return dist2 <= radius_mm ** 2 + 1e-9


def suv_peak(suv: np.ndarray, lesion: np.ndarray, spacing_zyx: Sequence[float],
             radius_mm: float = PEAK_SPHERE_RADIUS_MM) -> float:
    """SUVpeak: maximum over lesion voxels of the mean SUV in a 1-ml sphere centred there.

    The sphere may extend beyond the lesion boundary (it samples the surrounding image);
    voxels outside the image field of view are excluded from the mean.
    """
    if not lesion.any():
        return 0.0
    kernel = sphere_kernel(spacing_zyx, radius_mm)
    pad = [k // 2 for k in kernel.shape]
    idx = np.argwhere(lesion)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + np.array(pad) + 1, suv.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    crop = suv[sl].astype(np.float64)
    k = kernel.astype(np.float64)
    total = ndimage.correlate(crop, k, mode="constant", cval=0.0)
    count = ndimage.correlate(np.ones_like(crop), k, mode="constant", cval=0.0)
    mean = total / np.maximum(count, 1.0)
    return float(mean[lesion[sl]].max())


def lesion_table(suv: np.ndarray, labels: np.ndarray, spacing_zyx: Sequence[float]) -> pd.DataFrame:
    """Per-lesion PET biomarkers for an instance-labelled mask."""
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    rows: list[dict[str, Any]] = []
    objects = ndimage.find_objects(labels)
    for lab0, box in enumerate(objects):
        if box is None:
            continue
        lab = lab0 + 1
        m = labels[box] == lab
        n = int(m.sum())
        if n == 0:
            continue
        vals = suv[box][m].astype(np.float64)
        full = np.zeros(labels.shape, dtype=bool)
        full[box] = m
        cz, cy, cx = (np.argwhere(m).mean(0) + [b.start for b in box]) * np.asarray(spacing_zyx)
        mtv = n * voxel_ml
        mean = float(vals.mean())
        rows.append({
            "lesion_label": lab, "n_voxels": n, "suvmax": float(vals.max()),
            "suvpeak": suv_peak(suv, full, spacing_zyx), "suvmean": mean,
            "mtv_ml": mtv, "tlg": mtv * mean,
            "centroid_z_mm": float(cz), "centroid_y_mm": float(cy), "centroid_x_mm": float(cx),
        })
    return pd.DataFrame(rows, columns=list(LESION_COLUMNS))


def aggregate_lesions(les: pd.DataFrame) -> dict[str, float]:
    """Patient-visit aggregate of a lesion table; an empty table gives observed zeros."""
    if les.empty:
        return {k: 0.0 for k in AGGREGATE_FEATURES}
    mtv_sum = float(les["mtv_ml"].sum())
    tlg_sum = float(les["tlg"].sum())
    largest = les.loc[les["mtv_ml"].idxmax()]
    dominant = les.loc[les["tlg"].idxmax()]
    return {
        "lesion_count": float(len(les)),
        "suvmax_max": float(les["suvmax"].max()),
        "suvpeak_max": float(les["suvpeak"].max()),
        "suvmean_union": tlg_sum / mtv_sum if mtv_sum > 0 else 0.0,
        "mtv_sum": mtv_sum,
        "tlg_sum": tlg_sum,
        "mtv_largest": float(largest["mtv_ml"]),
        "tlg_largest": float(largest["tlg"]),
        "dominant_suvmax": float(dominant["suvmax"]),
        "dominant_suvpeak": float(dominant["suvpeak"]),
        "dominant_mtv": float(dominant["mtv_ml"]),
        "dominant_tlg": float(dominant["tlg"]),
        "suvmax_mean": float(les["suvmax"].mean()),
        "suvpeak_mean": float(les["suvpeak"].mean()),
        "mtv_mean": float(les["mtv_ml"].mean()),
        "tlg_mean": float(les["tlg"].mean()),
    }


def compute_visit_biomarkers(suv: np.ndarray, labels: np.ndarray, spacing_zyx: Sequence[float],
                             perturb: str = "none") -> tuple[dict[str, float], pd.DataFrame]:
    """Aggregate and per-lesion biomarkers for one visit from arrays."""
    suv = np.nan_to_num(np.asarray(suv, dtype=np.float32), nan=0.0)
    labels = perturb_labels(relabel_instances(labels), perturb)
    les = lesion_table(suv, labels, spacing_zyx)
    return aggregate_lesions(les), les


# --------------------------------------------------------------------------- extraction
def _visit_worker(job: VisitInputs, perturb: str = "none") -> dict[str, Any]:
    suv, spacing = image_to_array(job.pet)
    labels, lspacing = image_to_array(job.lesions, dtype=np.int32)
    if labels.shape != suv.shape:
        raise ValueError(f"lesion mask shape {labels.shape} != PET shape {suv.shape}")
    if not np.allclose(spacing, lspacing, rtol=1e-3, atol=1e-3):
        raise ValueError(f"lesion mask spacing {lspacing} != PET spacing {spacing}")
    agg, les = compute_visit_biomarkers(suv, labels, spacing, perturb=perturb)
    row: dict[str, Any] = {"patient_id": job.patient_id, "visit": job.visit,
                           "scanner": scanner_label(read_meta(job.meta)),
                           "observed": True, "perturbation": perturb, **agg}
    lesions = les.assign(patient_id=job.patient_id, visit=job.visit).to_dict(orient="records")
    return {"patient_id": job.patient_id, "visit": job.visit, "row": row, "lesions": lesions}


def _inputs(job: VisitInputs) -> list:
    return [job.pet, job.lesions]


def extract(paths: Paths, patients: Sequence[str] | None = None, workers: int = 2,
            perturb: str = "none", force: bool = False) -> pd.DataFrame:
    """Compute ``biomarkers.parquet`` (and ``biomarkers_lesions.parquet``) for all visits
    with a lesion mask. Returns the per-visit table."""
    jobs = discover_visits(paths, patients, require_lesions=True)
    n_all = len(discover_visits(paths, patients))
    if n_all > len(jobs):
        log.info("%d of %d converted visits have no lesion mask yet and are skipped",
                 n_all - len(jobs), n_all)
    suffix = "" if perturb == "none" else f"_{perturb}"
    results = run_cached_jobs(
        f"features_biomarkers{suffix}", jobs, functools.partial(_visit_worker, perturb=perturb),
        cache_dir=paths.features / "cache" / f"biomarkers{suffix}", inputs_of=_inputs,
        workers=workers, force=force, status_dir=paths.status,
    )
    ok = [r for r in results if "row" in r]
    cols = ["patient_id", "visit", "scanner", "observed", "perturbation", *AGGREGATE_FEATURES]
    visits = pd.DataFrame([r["row"] for r in ok], columns=cols)
    visits = visits.sort_values(["patient_id", "visit"], key=_visit_sort_key).reset_index(drop=True)
    lesions = pd.DataFrame([le for r in ok for le in r["lesions"]],
                           columns=["patient_id", "visit", *LESION_COLUMNS])
    write_parquet_atomic(visits, table_path(paths, "biomarkers", perturb))
    write_parquet_atomic(lesions, table_path(paths, "biomarkers_lesions", perturb))
    log.info("wrote %d visit rows and %d lesion rows (%d failures)", len(visits), len(lesions),
             len(results) - len(ok))
    return visits


def _visit_sort_key(col: pd.Series) -> pd.Series:
    if col.name == "visit":
        return col.map({"pre": 0, "post": 1}).fillna(2)
    return col


# --------------------------------------------------------------------------- longitudinal
def longitudinal_change(pre: pd.DataFrame, post: pd.DataFrame, dt_days: pd.Series,
                        features: Sequence[str], eps: float = 1e-6) -> pd.DataFrame:
    """Absolute change, change per day and percentage change between visits.

    ``pre`` and ``post`` are indexed by ``patient_id``. A patient missing a visit gets
    NaN changes; percentage change is NaN whenever the pretreatment value is missing.
    """
    idx = pre.index.union(post.index)
    pre = pre.reindex(idx)
    post = post.reindex(idx)
    dt = dt_days.reindex(idx).astype(float)
    out: dict[str, pd.Series] = {}
    for f in features:
        q0 = pre[f].astype(float)
        q1 = post[f].astype(float)
        d = q1 - q0
        out[f"pre_{f}"] = q0
        out[f"post_{f}"] = q1
        out[f"delta_{f}"] = d
        out[f"rate_{f}"] = d / np.maximum(dt, eps)
        out[f"pct_{f}"] = (100.0 * d / (q0.abs() + eps)).where(q0.notna())
    return pd.DataFrame(out, index=idx)


def residual_burden_index(tlg_pre: pd.Series, tlg_post: pd.Series) -> pd.Series:
    """Residual glycolytic burden on a log scale: ``log1p(TLG1) / log1p(TLG0)``.

    0 means no residual lesion; 1 means post-treatment TLG equal to baseline; values above
    1 indicate progression. Undefined (NaN) when baseline TLG is zero or missing.
    """
    num = np.log1p(tlg_post.astype(float).clip(lower=0))
    den = np.log1p(tlg_pre.astype(float).clip(lower=0))
    return (num / den.where(den > 0)).rename("residual_burden_index")


def response_label(pre: pd.DataFrame, post: pd.DataFrame) -> pd.Series:
    """Descriptive PERCIST-style metabolic-response label from maximum SUVpeak.

    ``complete``: no residual lesion; ``progressive``: SUVpeak increase >= 30 % and
    >= 0.8 SUV or more lesions than at baseline; ``partial``: decrease >= 30 % and
    >= 0.8 SUV; otherwise ``stable``. For display only.
    """
    idx = pre.index.intersection(post.index)
    p0 = pre.loc[idx, "suvpeak_max"].astype(float)
    p1 = post.loc[idx, "suvpeak_max"].astype(float)
    n0 = pre.loc[idx, "lesion_count"].astype(float)
    n1 = post.loc[idx, "lesion_count"].astype(float)
    d = p1 - p0
    rel = 100.0 * d / p0.where(p0 > 0)
    lab = pd.Series("stable", index=idx, dtype=object)
    lab[(rel <= -RESPONSE_REL_THRESHOLD) & (d <= -RESPONSE_ABS_THRESHOLD)] = "partial"
    lab[((rel >= RESPONSE_REL_THRESHOLD) & (d >= RESPONSE_ABS_THRESHOLD)) | (n1 > n0)] = "progressive"
    lab[n1 == 0] = "complete"
    return lab.rename("response_label")


def build_longitudinal(paths: Paths, eps: float = 1e-6, perturb: str = "none") -> pd.DataFrame:
    """Assemble ``longitudinal.parquet`` keyed by ``patient_id``.

    Combines biomarker aggregates (always) and organ-context core measurements (when
    ``organ_context.parquet`` exists) with the scan interval ``dt_days``.
    """
    bio_path = table_path(paths, "biomarkers", perturb)
    if not bio_path.exists():
        raise FileNotFoundError(f"{bio_path} not found; run the extract stage first")
    bio = pd.read_parquet(bio_path)
    dt = load_scan_intervals(paths)
    pre = bio[bio["visit"] == "pre"].set_index("patient_id")
    post = bio[bio["visit"] == "post"].set_index("patient_id")
    out = longitudinal_change(pre, post, dt, AGGREGATE_FEATURES, eps=eps)
    out["residual_burden_index"] = residual_burden_index(out["pre_tlg_sum"], out["post_tlg_sum"])
    out["response_label"] = response_label(pre, post).reindex(out.index)
    oc_path = table_path(paths, "organ_context", perturb)
    if oc_path.exists():
        from .organ_context import organ_longitudinal

        oc = organ_longitudinal(pd.read_parquet(oc_path), dt, eps=eps)
        out = out.join(oc, how="outer")
    out.insert(0, "dt_days", dt.reindex(out.index))
    out.insert(1, "has_pre", out.index.isin(pre.index))
    out.insert(2, "has_post", out.index.isin(post.index))
    out = out.reset_index().rename(columns={"index": "patient_id"}).sort_values("patient_id")
    name = "longitudinal" if perturb == "none" else f"longitudinal_{perturb}"
    write_parquet_atomic(out.reset_index(drop=True), paths.features / f"{name}.parquet")
    log.info("wrote %s: %d patients, %d columns (%d with scan interval)", name, len(out),
             out.shape[1], int(out["dt_days"].notna().sum()))
    return out


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=("all", "extract", "longitudinal"), default="all")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--perturb", choices=PERTURBATIONS, default="none")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    configure_logging()
    paths = get_paths()
    if args.stage in ("all", "extract"):
        extract(paths, args.patients, args.workers, args.perturb, args.force)
    if args.stage in ("all", "longitudinal"):
        if table_path(paths, "biomarkers", args.perturb).exists():
            build_longitudinal(paths, eps=args.eps, perturb=args.perturb)
        else:
            log.warning("no biomarker table; longitudinal stage skipped")


if __name__ == "__main__":
    main()
