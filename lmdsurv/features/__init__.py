"""Quantitative PET/CT feature extraction and feature preprocessing.

Sub-modules
-----------
``biomarkers``     lesion- and patient-level PET biomarkers and longitudinal change
``organ_context``  extra-tumoral thoracic organ measurements (lungs, heart, mediastinum)

This package module holds the input/output helpers shared by the extractors:
visit discovery, image loading, mask perturbation, scan-interval and scanner
lookup, and a cached, resumable multiprocessing job runner.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import VISITS, Paths
from ..data import worker_context
from ..status import StatusWriter

log = logging.getLogger("lmdsurv.features")

#: Index columns of every per-visit feature table.
VISIT_KEYS = ("patient_id", "visit")

#: Candidate column / key names holding the study day relative to baseline.
DAY_FIELDS = (
    "day", "study_day", "days_from_baseline", "offset_days", "relative_day", "visit_day",
    "longitudinal_offset_days", "longitudinal_temporal_offset", "days",
)

#: Candidate key names holding scanner identity in ``meta.json``.
SCANNER_MODEL_FIELDS = ("scanner_model", "ManufacturerModelName", "manufacturer_model_name",
                        "model", "scanner")
SCANNER_MAKER_FIELDS = ("manufacturer", "Manufacturer")

PERTURBATIONS = ("none", "erode", "dilate")


# --------------------------------------------------------------------------- visits
@dataclass(frozen=True)
class VisitInputs:
    """File locations for one patient visit."""

    patient_id: str
    visit: str
    pet: Path
    ct: Path
    ct_on_pet: Path
    meta: Path
    mask_dir: Path

    @property
    def lesions(self) -> Path:
        return self.mask_dir / "lesions.nii.gz"

    def organ(self, name: str) -> Path:
        return self.mask_dir / f"{name}.nii.gz"

    @property
    def key(self) -> tuple[str, str]:
        return (self.patient_id, self.visit)


def discover_visits(paths: Paths, patients: Sequence[str] | None = None,
                    require_lesions: bool = False) -> list[VisitInputs]:
    """List patient visits with a converted SUV PET volume.

    Parameters
    ----------
    paths:
        Project paths.
    patients:
        Optional subset of patient identifiers.
    require_lesions:
        Only return visits whose lesion instance mask exists.
    """
    out: list[VisitInputs] = []
    if not paths.nifti.exists():
        return out
    wanted = set(patients) if patients else None
    for pdir in sorted(p for p in paths.nifti.iterdir() if p.is_dir()):
        if wanted is not None and pdir.name not in wanted:
            continue
        for visit in VISITS:
            vdir = pdir / visit
            pet = vdir / "pet_suv.nii.gz"
            if not pet.exists():
                continue
            rec = VisitInputs(
                patient_id=pdir.name, visit=visit, pet=pet, ct=vdir / "ct.nii.gz",
                ct_on_pet=vdir / "ct_on_pet.nii.gz", meta=vdir / "meta.json",
                mask_dir=paths.masks / pdir.name / visit,
            )
            if require_lesions and not rec.lesions.exists():
                continue
            out.append(rec)
    return out


# --------------------------------------------------------------------------- images
def load_image(path: Path | str):
    """Read an image with SimpleITK."""
    import SimpleITK as sitk

    return sitk.ReadImage(str(path))


def image_to_array(path: Path | str, dtype: Any = np.float32) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Read an image as a ``(z, y, x)`` array plus voxel spacing ``(z, y, x)`` in mm."""
    import SimpleITK as sitk

    img = load_image(path)
    arr = sitk.GetArrayFromImage(img).astype(dtype, copy=False)
    sx, sy, sz = img.GetSpacing()
    return arr, (float(sz), float(sy), float(sx))


def relabel_instances(labels: np.ndarray) -> np.ndarray:
    """Return an instance-labelled mask.

    Multi-label masks are returned unchanged. A binary mask (labels ``{0, 1}``) is
    split into 26-connected components so that each component is one lesion.
    """
    from scipy import ndimage

    labels = np.asarray(labels)
    if labels.max(initial=0) <= 1:
        cc, _ = ndimage.label(labels > 0, structure=np.ones((3, 3, 3), dtype=bool))
        return cc.astype(np.int32)
    return labels.astype(np.int32, copy=False)


def perturb_labels(labels: np.ndarray, mode: str) -> np.ndarray:
    """Apply a one-voxel boundary perturbation to an instance mask.

    ``erode`` removes the outer voxel shell of the lesion union (instances keep their
    labels; lesions that vanish are dropped). ``dilate`` grows every instance by one
    voxel (6-connectivity) into background voxels only, so instances never overwrite
    each other. ``none`` returns the input.
    """
    from scipy import ndimage

    if mode == "none":
        return labels
    struct = ndimage.generate_binary_structure(3, 1)
    if mode == "erode":
        keep = ndimage.binary_erosion(labels > 0, structure=struct, border_value=0)
        return np.where(keep, labels, 0).astype(labels.dtype)
    if mode == "dilate":
        grown = ndimage.grey_dilation(labels, footprint=struct)
        return np.where(labels > 0, labels, grown).astype(labels.dtype)
    raise ValueError(f"unknown perturbation {mode!r}; expected one of {PERTURBATIONS}")


# --------------------------------------------------------------------------- metadata
def _find_key(obj: Any, keys: Iterable[str]) -> Any:
    """Depth-first lookup of the first matching key in nested dict/list structures."""
    keys = tuple(keys)
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] not in (None, ""):
                return obj[k]
        for v in obj.values():
            hit = _find_key(v, keys)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = _find_key(v, keys)
            if hit is not None:
                return hit
    return None


def read_meta(path: Path) -> dict[str, Any]:
    """Read a ``meta.json`` file; returns an empty dict when absent or unreadable."""
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def scanner_label(meta: dict[str, Any]) -> str:
    """Scanner batch label (``"<manufacturer> <model>"``) from visit metadata.

    PET-specific metadata (a ``pet`` sub-dictionary) takes precedence when present.
    """
    src = meta.get("pet") if isinstance(meta.get("pet"), dict) else meta
    model = _find_key(src, SCANNER_MODEL_FIELDS) or _find_key(meta, SCANNER_MODEL_FIELDS)
    maker = _find_key(src, SCANNER_MAKER_FIELDS) or _find_key(meta, SCANNER_MAKER_FIELDS)
    label = " ".join(str(x).strip() for x in (maker, model) if x not in (None, ""))
    return label or "unknown"


def load_scanner_batches(paths: Paths, patients: Sequence[str] | None = None) -> pd.DataFrame:
    """Scanner batch per patient visit, keyed by ``(patient_id, visit)``."""
    rows = [{"patient_id": v.patient_id, "visit": v.visit, "scanner": scanner_label(read_meta(v.meta))}
            for v in discover_visits(paths, patients)]
    return pd.DataFrame(rows, columns=["patient_id", "visit", "scanner"])


def _visit_days_from_table(df: pd.DataFrame) -> pd.DataFrame | None:
    cols = {c.lower(): c for c in df.columns}
    pid = cols.get("patient_id") or cols.get("patientid")
    visit = cols.get("visit")
    day = next((cols[c] for c in DAY_FIELDS if c in cols), None)
    if pid is None or visit is None or day is None:
        return None
    sub = df[[pid, visit, day]].dropna()
    sub.columns = ["patient_id", "visit", "day"]
    sub = sub[sub["visit"].isin(VISITS)]
    sub["day"] = pd.to_numeric(sub["day"], errors="coerce")
    return sub.groupby(["patient_id", "visit"], as_index=False)["day"].min()


def load_scan_intervals(paths: Paths) -> pd.Series:
    """Days between the pre- and post-treatment scans, indexed by ``patient_id``.

    Sources, in order of precedence: ``derived/visits.parquet`` (a study-day column per
    patient visit), ``derived/cohort.parquet`` (``scan_interval_days``), and the study
    day recorded in each visit's ``meta.json``.
    """
    series: list[pd.Series] = []
    visits_tab = paths.derived / "visits.parquet"
    if visits_tab.exists():
        try:
            days = _visit_days_from_table(pd.read_parquet(visits_tab))
            if days is not None and len(days):
                wide = days.pivot(index="patient_id", columns="visit", values="day")
                if {"pre", "post"} <= set(wide.columns):
                    series.append((wide["post"] - wide["pre"]).dropna())
        except Exception as exc:  # noqa: BLE001 - malformed optional table
            log.warning("could not read %s: %s", visits_tab, exc)
    cohort_tab = paths.derived / "cohort.parquet"
    if cohort_tab.exists():
        try:
            coh = pd.read_parquet(cohort_tab)
            if {"patient_id", "scan_interval_days"} <= set(coh.columns):
                series.append(coh.set_index("patient_id")["scan_interval_days"].dropna().astype(float))
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read %s: %s", cohort_tab, exc)
    meta_days: dict[str, dict[str, float]] = {}
    for v in discover_visits(paths):
        d = _find_key(read_meta(v.meta), DAY_FIELDS)
        try:
            meta_days.setdefault(v.patient_id, {})[v.visit] = float(d)
        except (TypeError, ValueError):
            continue
    if meta_days:
        md = pd.DataFrame.from_dict(meta_days, orient="index")
        if {"pre", "post"} <= set(md.columns):
            series.append((md["post"] - md["pre"]).dropna())
    if not series:
        return pd.Series(dtype=float, name="dt_days")
    out = series[0]
    for s in series[1:]:
        out = out.combine_first(s)
    out.index.name = "patient_id"
    return out.astype(float).rename("dt_days")


# --------------------------------------------------------------------------- outputs
def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write a parquet file atomically (temporary file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def table_path(paths: Paths, name: str, perturb: str = "none") -> Path:
    """Location of a feature table; perturbed variants carry a ``_<mode>`` suffix."""
    suffix = "" if perturb == "none" else f"_{perturb}"
    return paths.features / f"{name}{suffix}.parquet"


def _cache_valid(cache: Path, inputs: Sequence[Path]) -> bool:
    if not cache.exists():
        return False
    newest = max((p.stat().st_mtime for p in inputs if p.exists()), default=0.0)
    return cache.stat().st_mtime >= newest


def run_cached_jobs(
    name: str,
    jobs: Sequence[VisitInputs],
    worker: Callable[[VisitInputs], dict[str, Any]],
    cache_dir: Path,
    inputs_of: Callable[[VisitInputs], Sequence[Path]],
    workers: int = 2,
    force: bool = False,
    status_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run ``worker`` over visits with a per-visit JSON cache.

    A cached result is reused when it is newer than all of its input files, making
    the extraction idempotent and resumable after interruption. Results of failed
    jobs are logged and recorded as ``{"error": ...}`` without being cached.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    status = StatusWriter(name, total=len(jobs), directory=status_dir)
    results: list[dict[str, Any]] = []
    pending: list[VisitInputs] = []
    for job in jobs:
        cache = cache_dir / f"{job.patient_id}__{job.visit}.json"
        if not force and _cache_valid(cache, inputs_of(job)):
            with open(cache) as f:
                results.append(json.load(f))
            status.step(message=f"cached {job.patient_id} {job.visit}")
        else:
            pending.append(job)
    log.info("%s: %d visits cached, %d to compute", name, len(jobs) - len(pending), len(pending))
    n_fail = 0

    def _store(job: VisitInputs, res: dict[str, Any]) -> None:
        cache = cache_dir / f"{job.patient_id}__{job.visit}.json"
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, cache)
        results.append(res)

    t0 = time.time()
    try:
        if workers <= 1 or len(pending) <= 1:
            for job in pending:
                try:
                    _store(job, worker(job))
                except Exception as exc:
                    n_fail += 1
                    log.exception("%s failed for %s %s", name, *job.key)
                    results.append({"patient_id": job.patient_id, "visit": job.visit, "error": str(exc)})
                status.step(message=f"{job.patient_id} {job.visit}", failed=n_fail)
        else:
            ctx = worker_context()
            with ProcessPoolExecutor(max_workers=min(workers, len(pending)), mp_context=ctx) as pool:
                futs = {pool.submit(worker, job): job for job in pending}
                for fut in as_completed(futs):
                    job = futs[fut]
                    try:
                        _store(job, fut.result())
                    except Exception as exc:  # noqa: BLE001
                        n_fail += 1
                        log.error("%s failed for %s %s: %s", name, job.patient_id, job.visit, exc)
                        results.append({"patient_id": job.patient_id, "visit": job.visit, "error": str(exc)})
                    status.step(message=f"{job.patient_id} {job.visit}", failed=n_fail)
    except BaseException as exc:
        status.fail(f"interrupted: {exc!r}")
        raise
    status.finish(message=f"{len(jobs)} visits ({len(pending)} computed, {n_fail} failed) "
                          f"in {time.time() - t0:.0f}s")
    return results


def configure_logging(level: int = logging.INFO) -> None:
    """Default console logging for the feature CLIs."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


__all__ = [
    "PERTURBATIONS",
    "VISIT_KEYS",
    "VisitInputs",
    "configure_logging",
    "discover_visits",
    "image_to_array",
    "load_image",
    "load_scan_intervals",
    "load_scanner_batches",
    "perturb_labels",
    "read_meta",
    "relabel_instances",
    "run_cached_jobs",
    "scanner_label",
    "table_path",
    "write_parquet_atomic",
]
