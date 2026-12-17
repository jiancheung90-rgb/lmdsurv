"""Thoracic organ masks and automated PET/CT lesion segmentation.

For every converted visit (``<nifti>/<PatientID>/<visit>/``) this module writes,
on the native PET grid, into ``<masks>/<PatientID>/<visit>/``::

    lung_left.nii.gz  lung_right.nii.gz  heart.nii.gz  mediastinum.nii.gz  body.nii.gz
    lesions.nii.gz          uint16 lesion instance labels (1..N, ordered by TLG)
    lesion_union.nii.gz     uint8 union of all accepted lesions
    heart_pet.nii.gz        heart mask translated onto the heart as seen on PET (respiratory offset)
    treated_region.nii.gz   post-treatment visits: pre-treatment lesions propagated to this scan, dilated
    segmentation.json       lesion rule, central read used, tuned parameters, per-lesion statistics,
                            rejected candidates with reasons, references, QC flags

The work is split into three stages:

1. **Organ labelling (GPU).**  TotalSegmentator (``total`` task) is applied to
   the native CT and its multilabel output is stored as ``totalseg_ct.nii.gz``
   (uint8, CT grid).  Workers are sharded across GPUs as separate processes.
2. **Mask derivation and lesion stage (CPU).**  Labels are resampled to the
   PET grid (nearest neighbour) and grouped into lungs, heart, mediastinum,
   body and auxiliary structures (liver, aorta and great vessels, oesophagus,
   bone and vertebrae, abdominal organs).  Visits without CT, or whose CT could
   not be labelled, use atlas transfer or CT Hounsfield fallbacks recorded as
   ``organ_source``.  Lesion candidates are seeded local maxima contoured at a
   background-corrected adaptive threshold (:func:`generate_candidates`);
   pre-treatment visits keep every unexcluded candidate, post-treatment visits
   follow the central lesion-evaluation read where one exists
   (:func:`segment_lesions`).  Pre-treatment visits are processed before
   post-treatment visits, whose treated region depends on them.
3. **Summaries.**  ``derived/segmentation_index.parquet`` (one row per visit),
   ``derived/segmentation_lesions.parquet`` (one row per accepted lesion) and
   ``derived/segmentation_form_agreement.json`` (agreement with the central
   read per partition, response classes).

Free parameters of the lesion stage are selected on development-partition
visits only (``tune``); see ``derived/segmentation_tuning.json``.  All stages
are idempotent: outputs carry a fingerprint of their inputs and of the
algorithm version and are recomputed only when either changes.

Usage::

    python -m lmdsurv.data.segmentation run --gpus 0 --per-gpu 1 --workers 2
    python -m lmdsurv.data.segmentation totalseg --shard 0/1            # one GPU worker
    python -m lmdsurv.data.segmentation segment --workers 2             # CPU stage plus summaries
    python -m lmdsurv.data.segmentation agreement                       # summaries only

The defaults contain the development cohort selections. Optionally repeat
the grid searches after segmentation to compare selections with those defaults::

    python -m lmdsurv.data.segmentation tune --stage pre --workers 2
    python -m lmdsurv.data.segmentation tune --stage post --workers 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage, signal

from .. import __version__
from ..config import Paths, case_from_patient_id, get_paths
from ..status import StatusWriter
from . import worker_context

log = logging.getLogger("lmdsurv.data.segmentation")

SEGMENTATION_VERSION = 3
TUNING_FILE = "segmentation_tuning.json"
TOTALSEG_FILE = "totalseg_ct.nii.gz"
TOTALSEG_META = "totalseg.json"
SEGMENTATION_JSON = "segmentation.json"
ORGAN_FILES = ("lung_left", "lung_right", "heart", "mediastinum", "body")

# TotalSegmentator v2 ``total`` task label identifiers used by this module.
TS_LABELS: dict[str, int] = {
    "spleen": 1, "kidney_right": 2, "kidney_left": 3, "gallbladder": 4, "liver": 5, "stomach": 6,
    "pancreas": 7, "adrenal_gland_right": 8, "adrenal_gland_left": 9,
    "lung_upper_lobe_left": 10, "lung_lower_lobe_left": 11, "lung_upper_lobe_right": 12,
    "lung_middle_lobe_right": 13, "lung_lower_lobe_right": 14, "esophagus": 15, "trachea": 16,
    "thyroid_gland": 17, "small_bowel": 18, "duodenum": 19, "colon": 20, "urinary_bladder": 21,
    "prostate": 22, "sacrum": 25, "heart": 51, "aorta": 52, "pulmonary_vein": 53,
    "brachiocephalic_trunk": 54, "subclavian_artery_right": 55, "subclavian_artery_left": 56,
    "common_carotid_artery_right": 57, "common_carotid_artery_left": 58,
    "brachiocephalic_vein_left": 59, "brachiocephalic_vein_right": 60, "atrial_appendage_left": 61,
    "superior_vena_cava": 62, "inferior_vena_cava": 63, "portal_vein_and_splenic_vein": 64,
    "humerus_left": 69, "humerus_right": 70, "scapula_left": 71, "scapula_right": 72,
    "clavicula_left": 73, "clavicula_right": 74, "spinal_cord": 79, "autochthon_left": 86,
    "autochthon_right": 87, "brain": 90, "skull": 91, "sternum": 116, "costal_cartilages": 117,
}
_VERTEBRAE = tuple(range(26, 51))          # S1 .. C1
_RIBS = tuple(range(92, 116))              # left 1-12, right 1-12

TS_GROUPS: dict[str, tuple[int, ...]] = {
    "lung_left": (10, 11),
    "lung_right": (12, 13, 14),
    "heart": (51, 61),
    "aorta": (52,),
    "great_vessels": (52, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63),
    "systemic_veins": (59, 60, 62, 63),            # injection route: tracer stasis possible
    "arteries_pulmonary_veins": (52, 53, 54, 55, 56, 57, 58),
    "esophagus": (15,),
    "trachea": (16,),
    "liver": (5,),
    "bone": _VERTEBRAE + _RIBS + (25, 69, 70, 71, 72, 73, 74, 91, 116, 117),
    "vertebrae": _VERTEBRAE,
    "spinal_canal": (79,),
    "paraspinal": (86, 87),
    "abdominal_organs": (1, 2, 3, 4, 5, 6, 7, 8, 9, 18, 19, 20, 21, 22, 64),
    "brain": (90,),
    "thyroid": (17,),
}


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class SegmentationParams:
    """Constants of the lesion stage.

    Fields marked *tuned* were selected on development-partition (sample
    cohort) visits only with ``python -m lmdsurv.data.segmentation tune``; the
    selection record is ``derived/segmentation_tuning.json``.  All other values
    are fixed by the procedure definition.
    """

    # Reference uptake (PERCIST-style measurability threshold, used by the unguided post-treatment rule).
    percist_liver_factor: float = 1.5             # 1.5 x liver mean + 2 SD
    percist_bloodpool_factor: float = 2.0         # 2.0 x blood-pool mean + 2 SD when no liver is available
    percist_sd_factor: float = 2.0
    reference_clamp: tuple[float, float] = (2.0, 6.0)
    peak_volume_ml: float = 1.0
    liver_sphere_radius_mm: float = 15.0
    # Candidate seeds: local SUV maxima >= max(seed_suv_min, blood-pool mean + seed_bloodpool_sd x SD).
    seed_suv_min: float = 4.5                     # tuned
    seed_bloodpool_sd: float = 3.0                # tuned
    seed_separation_mm: float = 10.0
    # Contour: background + adaptive_fraction x (SUVmax - background), grown from the seed.
    adaptive_fraction: float = 0.35               # tuned
    adaptive_radius_mm: float = 120.0
    seed_max_radius_mm: float = 10.0              # SUVmax of a seed is taken within this radius
    background_shell_mm: tuple[float, float] = (15.0, 30.0)
    merge_saddle_ratio: float = 0.75              # watershed regions with a saddle above this ratio are merged
    # Exclusions.
    heart_interior_margin_mm: float = 5.0
    heart_pet_max_shift_mm: tuple[float, float, float] = (25.0, 15.0, 10.0)   # (z, y, x) respiratory limits
    arterial_bloodpool_sd: float = 4.0            # arterial overlap is blood pool below mean + this x SD
    overlap_fraction: float = 0.5                 # fraction of a candidate inside a structure to exclude it
    fat_hu: float = -50.0                         # CT density at the uptake peak below which non-lung uptake is fat
    fat_max_lung_fraction: float = 0.25
    air_hu: float = -900.0
    bone_hu: float = 300.0
    symmetric_tolerance_mm: float = 15.0          # mirror-image position tolerance of paired hilar/mediastinal foci
    symmetric_suv_ratio: float = 1.5              # SUVmax ratio of paired foci
    symmetric_max_suv: float = 6.0                # paired foci above this SUVmax are never called physiological
    symmetric_dominance: float = 0.6              # paired foci must stay below this fraction of the hottest lesion
    min_volume_ml: float = 0.5
    max_lesions: int = 10
    midline_tolerance_mm: float = 10.0
    min_contrast: float = 1.5                     # tuned: SUVmax / local background below which uptake is diffuse
    focal_contrast: float = 2.0                   # SUVmax / local background for a focal post-treatment lesion
    # Post-treatment rules.
    read_band: tuple[float, float] = (0.9, 1.1)   # tuned: accepted SUVmax / central-read SUVmax
    treated_margin_mm: float = 60.0               # tuned: dilation of the propagated pre-treatment lesion region
    unguided_abs_suvmax: float = 4.0              # unguided rule: any focal thoracic candidate at or above this SUVmax
    lung_alignment_min_dice: float = 0.7          # below this the treated region is flagged

    def digest(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    def tuned(self) -> dict[str, Any]:
        """The parameters selected on the development partition."""
        return {k: getattr(self, k) for k in TUNED_PARAMETERS}


TUNED_PARAMETERS = ("adaptive_fraction", "seed_suv_min", "seed_bloodpool_sd", "min_contrast", "read_band",
                    "treated_margin_mm")


DEFAULT_PARAMS = SegmentationParams()


# --------------------------------------------------------------------------- small helpers
def visit_mask_dir(paths: Paths, patient_id: str, visit: str) -> Path:
    return paths.masks / patient_id / visit


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"not JSON serialisable: {type(v)}")


def _f(v: float | None, nd: int = 4) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), nd)


def converted_visits(paths: Paths, patients: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """All visits whose conversion finished with status ``ok``."""
    out: list[dict[str, Any]] = []
    for meta_path in sorted(paths.nifti.glob("*/*/meta.json")):
        pid, visit = meta_path.parent.parent.name, meta_path.parent.name
        if patients and pid not in patients:
            continue
        meta = _read_json(meta_path)
        if not meta or meta.get("status") != "ok":
            continue
        d = meta_path.parent
        if not (d / "pet_suv.nii.gz").exists():
            continue
        has_ct = (d / "ct.nii.gz").exists() and (d / "ct_on_pet.nii.gz").exists()
        out.append({"patient_id": pid, "visit": visit, "nifti_dir": str(d), "meta": meta, "has_ct": has_ct})
    return out


def input_fingerprint(meta: dict[str, Any], has_ct: bool) -> dict[str, Any]:
    """Identity of the converted inputs of a visit."""
    return {
        "pet_series_uid": (meta.get("pet") or {}).get("series_uid"),
        "ct_series_uid": (meta.get("ct") or {}).get("series_uid") if has_ct else None,
        "convert_created": meta.get("created"),
        "convert_version": meta.get("convert_version"),
    }


# --------------------------------------------------------------------------- stage 1: TotalSegmentator
def totalseg_available() -> bool:
    """Whether the TotalSegmentator python package can be imported."""
    try:
        import importlib
        importlib.import_module("totalsegmentator.python_api")
    except Exception:  # pragma: no cover - depends on the environment
        return False
    return True


TOTALSEG_MAX_ATTEMPTS = 2


def totalseg_is_current(mask_dir: Path, fingerprint: dict[str, Any], mode: str) -> bool:
    """Whether labelling of these inputs is finished (failures are retried a bounded number of times)."""
    meta = _read_json(mask_dir / TOTALSEG_META)
    if not meta or meta.get("inputs") != fingerprint or meta.get("mode") != mode:
        return False
    if meta.get("status") == "failed":
        return int(meta.get("attempts", 1)) >= TOTALSEG_MAX_ATTEMPTS
    return meta.get("status") == "ok" and (mask_dir / TOTALSEG_FILE).exists()


def run_totalseg_visit(ct_path: Path, mask_dir: Path, fingerprint: dict[str, Any], *, mode: str = "fast",
                       device: str = "gpu", threads: int = 4) -> dict[str, Any]:
    """Label the native CT of one visit with TotalSegmentator and store the label map."""
    import nibabel as nib
    from totalsegmentator.python_api import totalsegmentator

    mask_dir.mkdir(parents=True, exist_ok=True)
    previous = _read_json(mask_dir / TOTALSEG_META) or {}
    attempts = 1
    if previous.get("inputs") == fingerprint and previous.get("mode") == mode and previous.get("status") == "failed":
        attempts = int(previous.get("attempts", 1)) + 1
    t0 = time.time()
    meta: dict[str, Any] = {"inputs": fingerprint, "mode": mode, "task": "total", "device": device,
                            "attempts": attempts, "lmdsurv_version": __version__, "created": time.time()}
    try:
        seg = totalsegmentator(str(ct_path), None, ml=True, task="total", fast=(mode == "fast"),
                               device=device, quiet=True, nr_thr_resamp=threads, nr_thr_saving=2)
        data = np.asanyarray(seg.dataobj).astype(np.uint8)
        img = nib.Nifti1Image(data, seg.affine)
        img.set_qform(seg.affine, code=1)
        img.set_sform(seg.affine, code=1)
        tmp = mask_dir / ("tmp_" + TOTALSEG_FILE)
        nib.save(img, str(tmp))
        os.replace(tmp, mask_dir / TOTALSEG_FILE)
        present = np.unique(data)
        meta.update(status="ok", seconds=round(time.time() - t0, 1), n_labels=int((present > 0).sum()))
    except Exception as exc:  # recorded and handled by the CPU stage through a fallback
        meta.update(status="failed", seconds=round(time.time() - t0, 1),
                    error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=5))
        (mask_dir / TOTALSEG_FILE).unlink(missing_ok=True)
    _write_json(mask_dir / TOTALSEG_META, meta)
    return meta


def totalseg_pending(paths: Paths, mode: str, patients: Sequence[str] | None = None,
                  force: bool = False) -> list[dict[str, Any]]:
    pending = []
    for v in converted_visits(paths, patients):
        if not v["has_ct"]:
            continue
        fp = input_fingerprint(v["meta"], True)
        md = visit_mask_dir(paths, v["patient_id"], v["visit"])
        if force or not totalseg_is_current(md, fp, mode):
            pending.append({**v, "fingerprint": fp})
    return pending


def _shard_of(patient_id: str, visit: str, n_shards: int) -> int:
    """Stable preferred shard of a visit (independent of which other visits are pending)."""
    return int(hashlib.sha1(f"{patient_id}/{visit}".encode()).hexdigest(), 16) % max(1, n_shards)


CLAIM_FILE = ".totalseg_claim"


def _claim(mask_dir: Path, stale_after_s: float) -> bool:
    """Atomically claim a visit for labelling; stale claims of crashed workers are taken over."""
    mask_dir.mkdir(parents=True, exist_ok=True)
    path = mask_dir / CLAIM_FILE
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > stale_after_s:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            return False
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()} {time.time()}\n")
        return True
    return False


def _private_totalseg_home(paths: Paths, shard: int) -> None:
    """Give this process its own TotalSegmentator configuration directory.

    TotalSegmentator rewrites a small JSON configuration file on every call;
    concurrent processes sharing it can read a partially written file.  The
    model weights stay shared.  Anonymous usage reporting is disabled.
    """
    if "TOTALSEG_HOME_DIR" in os.environ:
        return
    from totalsegmentator.config import get_weights_dir
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", str(get_weights_dir()))
    home = paths.data / ".totalseg_home" / f"shard{shard:02d}"
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "config.json"
    if not cfg.exists():
        _write_json(cfg, {"totalseg_id": f"lmdsurv_shard{shard:02d}", "send_usage_stats": False,
                          "prediction_counter": 0, "statistics_disclaimer_shown": True})
    os.environ["TOTALSEG_HOME_DIR"] = str(home)


def _totalseg_child(ct_path: str, mask_dir: str, fingerprint: dict[str, Any], mode: str, threads: int) -> None:
    """Child-process entry point: label one CT, then exit without waiting for inference helper processes."""
    code = 1
    try:
        run_totalseg_visit(Path(ct_path), Path(mask_dir), fingerprint, mode=mode, threads=threads)
        code = 0
    finally:
        logging.shutdown()
        os._exit(code)


def run_totalseg_shard(paths: Paths, *, shard: int, n_shards: int, mode: str = "fast", threads: int = 4,
                       patients: Sequence[str] | None = None, force: bool = False,
                       timeout_s: float = 1200.0) -> Counter[str]:
    """Label pending CTs, starting with those preferred by this shard (GPU set by ``CUDA_VISIBLE_DEVICES``).

    With ``force`` only the visits preferred by this shard are relabelled.  Every CT is labelled in a child process so that a stalled inference
    worker can be terminated after ``timeout_s`` without stopping the shard.
    """
    _private_totalseg_home(paths, shard)
    queue = totalseg_pending(paths, mode, patients, force)
    if force:
        queue = [v for v in queue if _shard_of(v["patient_id"], v["visit"], n_shards) == shard]
    # Visits preferred by this shard first, then the others: idle shards help with any backlog,
    # and claim files keep two shards from labelling the same CT.
    queue.sort(key=lambda r: (_shard_of(r["patient_id"], r["visit"], n_shards) != shard,
                              (_shard_of(r["patient_id"], r["visit"], n_shards) - shard) % max(1, n_shards),
                              r["patient_id"], r["visit"]))
    ctx = multiprocessing.get_context("spawn")
    counts: Counter[str] = Counter()
    for v in queue:
        md = visit_mask_dir(paths, v["patient_id"], v["visit"])
        if not force and totalseg_is_current(md, v["fingerprint"], mode):
            continue
        if not _claim(md, stale_after_s=timeout_s + 300.0):
            continue
        try:
            if not force and totalseg_is_current(md, v["fingerprint"], mode):
                continue
            proc = ctx.Process(target=_totalseg_child, args=(str(Path(v["nifti_dir"]) / "ct.nii.gz"), str(md),
                                                             v["fingerprint"], mode, threads))
            proc.start()
            proc.join(timeout_s)
            if proc.is_alive():
                proc.kill()
                proc.join()
                previous = _read_json(md / TOTALSEG_META) or {}
                attempts = (int(previous.get("attempts", 0)) + 1
                            if previous.get("inputs") == v["fingerprint"] else 1)
                _write_json(md / TOTALSEG_META, {"inputs": v["fingerprint"], "mode": mode, "task": "total",
                                                 "status": "failed", "attempts": attempts,
                                                 "error": f"timeout after {timeout_s:.0f} s",
                                                 "created": time.time(), "lmdsurv_version": __version__})
            meta = _read_json(md / TOTALSEG_META) or {}
            if meta.get("inputs") != v["fingerprint"]:
                meta = {"status": "failed", "error": f"labelling process exited with code {proc.exitcode}"}
        finally:
            (md / CLAIM_FILE).unlink(missing_ok=True)
        counts[str(meta.get("status"))] += 1
        log.info("totalseg %s %s %s %.0fs %s", v["patient_id"], v["visit"], meta.get("status"),
                 meta.get("seconds", 0) or 0, meta.get("error", ""))
    return counts


def run_totalseg_parallel(paths: Paths, *, gpus: Sequence[int], per_gpu: int, mode: str, threads: int,
                          status: StatusWriter, patients: Sequence[str] | None = None,
                          force: bool = False) -> dict[str, Any]:
    """Launch one labelling process per (GPU, slot) and wait for all of them."""
    queue = totalseg_pending(paths, mode, patients, force)
    n_total = len(queue)
    status.set(total=n_total, done=0, message=f"organ labelling: {n_total} CT volumes",
               extra={"phase": "totalseg"})
    if not n_total:
        return {"totalseg_queued": 0}
    n_shards = max(1, len(gpus) * per_gpu)
    procs: list[subprocess.Popen[bytes]] = []
    log_dir = paths.logs
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for k in range(n_shards):
        gpu = gpus[k % len(gpus)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads),
                   LMDSURV_WORKSPACE=str(paths.workspace.resolve()))
        cmd = [sys.executable, "-m", "lmdsurv.data.segmentation", "totalseg", "--shard", f"{k}/{n_shards}",
               "--mode", mode, "--threads", str(threads)]
        if patients:
            cmd += ["--patients", *patients]
        if force:
            cmd += ["--force"]
        with open(log_dir / f"totalseg_{stamp}_shard{k:02d}.log", "wb") as out:
            procs.append(subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT))
    pending = {(v["patient_id"], v["visit"]): v for v in queue}
    while True:
        done = 0
        for (pid, visit), v in pending.items():
            if totalseg_is_current(visit_mask_dir(paths, pid, visit), v["fingerprint"], mode):
                done += 1
        status.set(done=done, message=f"organ labelling {done}/{n_total}")
        if all(p.poll() is not None for p in procs):
            break
        time.sleep(10)
    codes = [p.returncode for p in procs]
    if any(codes):
        raise RuntimeError(f"TotalSegmentator workers exited with codes {codes}. Check logs in {log_dir}.")
    return {"totalseg_queued": n_total, "totalseg_exit_codes": codes}


# --------------------------------------------------------------------------- geometry helpers
def ball_offsets(radius_mm: float, spacing: Sequence[float]) -> np.ndarray:
    """Boolean footprint of a ball of ``radius_mm`` on a grid with (z, y, x) ``spacing``."""
    r = [max(1, int(np.floor(radius_mm / s))) for s in spacing]
    zz, yy, xx = np.meshgrid(*[np.arange(-k, k + 1) * s for k, s in zip(r, spacing)], indexing="ij")
    return (zz ** 2 + yy ** 2 + xx ** 2) <= radius_mm ** 2


def dilate_mm(mask: np.ndarray, radius_mm: float, spacing: Sequence[float]) -> np.ndarray:
    """Euclidean dilation by ``radius_mm``."""
    if not mask.any() or radius_mm <= 0:
        return mask.astype(bool, copy=True)
    return ndimage.distance_transform_edt(~mask, sampling=spacing) <= radius_mm


def erode_mm(mask: np.ndarray, radius_mm: float, spacing: Sequence[float]) -> np.ndarray:
    """Euclidean erosion by ``radius_mm`` (voxels deeper than the radius are kept)."""
    if not mask.any() or radius_mm <= 0:
        return mask.astype(bool, copy=True)
    return ndimage.distance_transform_edt(mask, sampling=spacing) > radius_mm


def fill_holes_slicewise(mask: np.ndarray) -> np.ndarray:
    """Fill holes in every axial slice and then in 3D."""
    out = np.zeros_like(mask, dtype=bool)
    for z in np.where(mask.any(axis=(1, 2)))[0]:
        out[z] = ndimage.binary_fill_holes(mask[z])
    return ndimage.binary_fill_holes(out)


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum_labels(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def remove_small(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask.astype(bool)
    sizes = ndimage.sum_labels(mask, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_voxels
    return keep[lab]


def _structure26() -> np.ndarray:
    return np.ones((3, 3, 3), dtype=bool)


# --------------------------------------------------------------------------- volumes
def _is_identity(img: sitk.Image) -> bool:
    return bool(np.allclose(np.array(img.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-4))


def to_processing_grid(img: sitk.Image) -> sitk.Image:
    """Axis-aligned copy of ``img`` (identity direction: x to patient left, y posterior, z superior)."""
    return img if _is_identity(img) else sitk.DICOMOrient(img, "LPS")


@dataclass
class VisitVolumes:
    """PET (and CT) of one visit on an identity-direction PET grid."""

    pet_img: sitk.Image                 # PET image as stored (output grid)
    ref: sitk.Image                     # processing grid (identity direction)
    suv: np.ndarray                     # (z, y, x)
    ct: np.ndarray | None               # HU on the processing grid
    ct_coverage: np.ndarray | None      # voxels inside the native CT field of view
    spacing: tuple[float, float, float]  # (z, y, x) millimetres

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.spacing)) / 1000.0

    def index_to_physical(self, idx_zyx: Sequence[float]) -> np.ndarray:
        """Physical (x, y, z) millimetres of a continuous (z, y, x) index."""
        p = self.ref.TransformContinuousIndexToPhysicalPoint([float(idx_zyx[2]), float(idx_zyx[1]),
                                                              float(idx_zyx[0])])
        return np.asarray(p, dtype=float)

    def to_output(self, arr: np.ndarray, dtype: Any) -> sitk.Image:
        img = sitk.GetImageFromArray(np.ascontiguousarray(arr.astype(dtype, copy=False)))
        img.CopyInformation(self.ref)
        if self.ref is not self.pet_img:
            img = sitk.Resample(img, self.pet_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                                img.GetPixelID())
        return img


def field_of_view_mask(reference: sitk.Image, info: sitk.Image | sitk.ImageFileReader) -> np.ndarray:
    """Voxels of ``reference`` whose centres fall inside the volume described by ``info``."""
    size = np.array(info.GetSize(), dtype=float)
    spacing = np.array(info.GetSpacing(), dtype=float)
    origin = np.array(info.GetOrigin(), dtype=float)
    direction = np.array(info.GetDirection(), dtype=float).reshape(3, 3)
    nz, ny, nx = reference.GetSize()[::-1]
    rs = np.array(reference.GetSpacing())
    ro = np.array(reference.GetOrigin())
    rd = np.array(reference.GetDirection()).reshape(3, 3)
    inv = np.linalg.inv(direction * spacing[None, :])
    out = np.zeros((nz, ny, nx), dtype=bool)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    for k in range(nz):
        idx = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k)], axis=0).astype(float)
        phys = ro[:, None] + (rd * rs[None, :]) @ idx
        c = inv @ (phys - origin[:, None])
        inside = np.all((c >= -0.5) & (c <= size[:, None] - 0.5), axis=0)
        out[k] = inside.reshape(ny, nx)
    return out


def load_visit(nifti_dir: Path, use_ct: bool = True) -> VisitVolumes:
    pet = sitk.ReadImage(str(nifti_dir / "pet_suv.nii.gz"), sitk.sitkFloat32)
    ref = to_processing_grid(pet)
    suv = np.clip(sitk.GetArrayFromImage(ref).astype(np.float32), 0.0, None)
    ct = cov = None
    if use_ct and (nifti_dir / "ct_on_pet.nii.gz").exists() and (nifti_dir / "ct.nii.gz").exists():
        ct_img = sitk.ReadImage(str(nifti_dir / "ct_on_pet.nii.gz"), sitk.sitkFloat32)
        ct_img = sitk.Resample(ct_img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, -1024.0, sitk.sitkFloat32)
        ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(nifti_dir / "ct.nii.gz"))
        reader.ReadImageInformation()
        cov = field_of_view_mask(ref, reader)
    sp = ref.GetSpacing()
    return VisitVolumes(pet_img=pet, ref=ref, suv=suv, ct=ct, ct_coverage=cov, spacing=(sp[2], sp[1], sp[0]))


def labels_on_grid(label_path: Path, ref: sitk.Image, transform: sitk.Transform | None = None) -> np.ndarray:
    """Resample a label map onto ``ref`` with nearest-neighbour interpolation."""
    lab = sitk.ReadImage(str(label_path))
    out = sitk.Resample(lab, ref, transform or sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(out)


def group_masks(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Anatomical groups (``TS_GROUPS``) of a TotalSegmentator label map."""
    lut_max = 256
    out: dict[str, np.ndarray] = {}
    for name, ids in TS_GROUPS.items():
        lut = np.zeros(lut_max, dtype=bool)
        lut[list(ids)] = True
        out[name] = lut[labels]
    return out


# --------------------------------------------------------------------------- organ masks
@dataclass
class OrganSet:
    """Organ masks on the processing grid plus auxiliary structures used for lesion exclusion."""

    masks: dict[str, np.ndarray]
    aux: dict[str, np.ndarray]
    source: str
    flags: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def body_from_pet(suv: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Body outline from PET uptake (smoothed SUV above a low background level)."""
    sm = ndimage.gaussian_filter(suv, sigma=[3.0 / s for s in spacing])
    pos = sm[sm > 0.05]
    thr = 0.3 if pos.size == 0 else min(0.3, 0.5 * float(np.median(pos)))
    m = ndimage.binary_opening(sm > thr, iterations=1)
    return fill_holes_slicewise(largest_component(m))


def body_from_ct(ct: np.ndarray, coverage: np.ndarray, suv: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Body outline from CT (HU > -500, largest component, holes filled); PET outside the CT field of view."""
    m = ndimage.binary_opening((ct > -500.0) & coverage, iterations=1)
    m = fill_holes_slicewise(largest_component(m))
    if not coverage.all():
        m |= body_from_pet(suv, spacing) & ~coverage
    return m


def mediastinum_from_masks(lung_left: np.ndarray, lung_right: np.ndarray, heart: np.ndarray,
                           central: np.ndarray, exclude: np.ndarray, body: np.ndarray,
                           spacing: Sequence[float]) -> np.ndarray:
    """Central thoracic compartment between the lungs, excluding heart, lungs and excluded tissue.

    On every axial slice in which both lungs are present the in-plane convex
    hull of the lungs is taken; central structures (great vessels, trachea,
    oesophagus) within the craniocaudal lung extent are added; lungs, heart,
    bone, spinal canal, paraspinal muscle and abdominal organs are removed.
    """
    from skimage.morphology import convex_hull_image

    lungs = lung_left | lung_right
    min_vox = max(3, int(round(100.0 / (spacing[1] * spacing[2]))))     # 1 cm2 per lung on the slice
    both = (lung_left.sum(axis=(1, 2)) >= min_vox) & (lung_right.sum(axis=(1, 2)) >= min_vox)
    zs = np.where(both)[0]
    med = np.zeros_like(lungs, dtype=bool)
    if zs.size == 0:
        return med
    for z in zs:
        med[z] = convex_hull_image(lungs[z])
    zmask = np.zeros(lungs.shape[0], dtype=bool)
    zmask[zs.min():zs.max() + 1] = True
    med |= central & zmask[:, None, None]
    med &= ~lungs & ~heart & ~exclude & body
    med = ndimage.binary_opening(med, iterations=1)
    return remove_small(med, max(1, int(round(2000.0 / float(np.prod(spacing))))))   # >= 2 ml


def heart_from_geometry(lung_left: np.ndarray, lung_right: np.ndarray, body: np.ndarray,
                        spacing: Sequence[float], ct: np.ndarray | None = None) -> np.ndarray:
    """Approximate heart: anterior three quarters of the inter-lung region in the lower half of the lungs."""
    from skimage.morphology import convex_hull_image

    lungs = lung_left | lung_right
    zs = np.where(lung_left.any(axis=(1, 2)) & lung_right.any(axis=(1, 2)))[0]
    heart = np.zeros_like(lungs, dtype=bool)
    if zs.size < 4:
        return heart
    z_lo, z_hi = int(zs.min()), int(zs.max())
    z_top = z_lo + int(round(0.5 * (z_hi - z_lo)))
    for z in range(z_lo, z_top + 1):
        if not lungs[z].any():
            continue
        hull = convex_hull_image(lungs[z]) & ~lungs[z]
        ys = np.where(hull.any(axis=1))[0]
        if ys.size == 0:
            continue
        y_cut = ys.min() + int(round(0.75 * (ys.max() - ys.min())))
        hull[y_cut:, :] = False
        heart[z] = hull
    if ct is not None:
        heart &= (ct > -200.0) & (ct < 250.0)
    heart &= body
    heart = ndimage.binary_opening(heart, iterations=1)
    heart = largest_component(heart)
    return fill_holes_slicewise(heart)


def lungs_from_ct(ct: np.ndarray, body: np.ndarray, coverage: np.ndarray,
                  spacing: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Left and right lungs from Hounsfield thresholds (HU < -400 inside the body)."""
    air = (ct < -400.0) & body & coverage
    air = ndimage.binary_opening(air, iterations=1)
    lab, n = ndimage.label(air)
    empty = np.zeros_like(air)
    if n == 0:
        return empty, empty.copy()
    sizes = ndimage.sum_labels(air, lab, index=np.arange(1, n + 1)) * float(np.prod(spacing)) / 1000.0
    order = [int(i) + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= 100.0][:2]
    if not order:
        return empty, empty.copy()
    lungs = np.isin(lab, order)
    lungs = fill_holes_slicewise(lungs) & (ct < -200.0)
    xs = np.where(body.any(axis=(0, 1)))[0]
    mid_x = 0.5 * (xs.min() + xs.max()) if xs.size else lungs.shape[2] / 2.0
    if len(order) == 2:
        c = [ndimage.center_of_mass(lab == k)[2] for k in order]
        left_k = order[int(np.argmax(c))]
        left, right = lungs & (lab == left_k), lungs & (lab != left_k)
        # Holes filled after labelling belong to the side whose label surrounds them.
        left |= lungs & ~(lab > 0) & (np.arange(lungs.shape[2])[None, None, :] >= mid_x)
        right = lungs & ~left
    else:
        xgrid = np.arange(lungs.shape[2])[None, None, :]
        left, right = lungs & (xgrid >= mid_x), lungs & (xgrid < mid_x)
    return left, right


def _registration_image(suv: np.ndarray, ref: sitk.Image) -> sitk.Image:
    img = sitk.GetImageFromArray(np.sqrt(np.clip(suv, 0.0, 4.0)).astype(np.float32))
    img.CopyInformation(ref)
    return img


def register_pet_affine(fixed: sitk.Image, moving: sitk.Image, seed: int = 1) -> tuple[sitk.Transform, float]:
    """Affine transform mapping ``fixed`` physical points into ``moving`` (PET to PET, mutual information).

    A coarse search over craniocaudal translations handles differences in
    scan range; it is followed by rigid and affine multi-resolution stages.
    """
    def method(shrink: Sequence[int], smooth: Sequence[float], iters: int) -> sitk.ImageRegistrationMethod:
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        r.SetMetricSamplingStrategy(r.RANDOM)
        r.SetMetricSamplingPercentage(0.15, seed)
        r.SetInterpolator(sitk.sitkLinear)
        r.SetOptimizerAsRegularStepGradientDescent(learningRate=4.0, minStep=0.01, numberOfIterations=iters,
                                                   relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetShrinkFactorsPerLevel(list(shrink))
        r.SetSmoothingSigmasPerLevel(list(smooth))
        r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
        return r

    fc = np.array(fixed.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2.0 for s in fixed.GetSize()]))
    mc = np.array(moving.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2.0 for s in moving.GetSize()]))
    fz = fixed.GetSize()[2] * fixed.GetSpacing()[2]
    mz = moving.GetSize()[2] * moving.GetSpacing()[2]
    span = 0.5 * abs(fz - mz) + 150.0
    probe = method([4], [1.0], 1)
    best = (np.inf, 0.0)
    for dz in np.arange(-span, span + 1e-6, 20.0):
        t = sitk.TranslationTransform(3, tuple((mc - fc) + np.array([0.0, 0.0, dz])))
        probe.SetInitialTransform(t, inPlace=False)
        try:
            val = probe.MetricEvaluate(fixed, moving)
        except RuntimeError:
            continue
        if val < best[0]:
            best = (val, float(dz))
    rigid = sitk.Euler3DTransform()
    rigid.SetCenter(tuple(fc))
    rigid.SetTranslation(tuple((mc - fc) + np.array([0.0, 0.0, best[1]])))
    r1 = method([4, 2], [2.0, 1.0], 150)
    r1.SetInitialTransform(rigid, inPlace=True)
    r1.Execute(fixed, moving)
    affine = sitk.AffineTransform(3)
    affine.SetCenter(rigid.GetCenter())
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    r2 = method([4, 2, 1], [2.0, 1.0, 0.0], 150)
    r2.SetInitialTransform(affine, inPlace=True)
    r2.Execute(fixed, moving)
    return affine, float(r2.GetMetricValue())


def organs_from_labels(labels: np.ndarray, vol: VisitVolumes, source: str,
                       flags: Sequence[str] = ()) -> OrganSet:
    """Organ and auxiliary masks from a TotalSegmentator label map on the processing grid."""
    g = group_masks(labels)
    return organs_from_groups(g, vol, source, flags)


def align_heart_to_pet(suv: np.ndarray, heart: np.ndarray, liver: np.ndarray, spacing: Sequence[float],
                       max_shift_mm: Sequence[float] = (30.0, 30.0, 30.0), cap: float = 8.0,
                       min_gain: float = 0.05) -> tuple[np.ndarray, tuple[float, float, float], float]:
    """Translate the CT heart mask onto the heart as seen on PET.

    PET is acquired during free breathing and CT often is not, so the heart
    (and the hot left-ventricular myocardium in particular) can sit several
    millimetres to centimetres away from the CT-derived mask.  The mask is
    shifted to maximise mean uptake (capped at ``cap`` SUV, liver voxels
    counting as zero) within an ellipsoidal search range; the shift is kept
    only if the mean improves by at least ``min_gain`` (relative).
    Returns the shifted mask, the shift in millimetres (z, y, x) and the gain.
    """
    coords = np.argwhere(heart)
    if coords.shape[0] < 50:
        return heart.copy(), (0.0, 0.0, 0.0), 0.0
    s = np.minimum(suv, cap).astype(np.float32)
    s[liver] = 0.0
    shape = np.array(suv.shape)
    rng = [int(np.floor(m / sp)) for m, sp in zip(max_shift_mm, spacing)]

    def score(shift: np.ndarray) -> float:
        idx = coords + shift
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        vals = np.zeros(coords.shape[0], np.float32)
        vals[ok] = s[tuple(idx[ok].T)]
        return float(vals.mean())

    base = score(np.zeros(3, int))
    best, best_shift = base, np.zeros(3, int)
    for dz in range(-rng[0], rng[0] + 1):
        for dy in range(-rng[1], rng[1] + 1):
            for dx in range(-rng[2], rng[2] + 1):
                v = np.array([dz, dy, dx])
                if sum((v[i] * spacing[i] / max_shift_mm[i]) ** 2 for i in range(3)) > 1.0:
                    continue
                sc = score(v)
                if sc > best:
                    best, best_shift = sc, v
    gain = (best - base) / base if base > 0 else 0.0
    if gain < min_gain:
        return heart.copy(), (0.0, 0.0, 0.0), float(gain)
    out = np.zeros_like(heart)
    idx = coords + best_shift
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    out[tuple(idx[ok].T)] = True
    return out, tuple(float(b * sp) for b, sp in zip(best_shift, spacing)), float(gain)


def add_pet_heart(org: OrganSet, vol: VisitVolumes) -> OrganSet:
    """Attach the PET-aligned heart (``aux['heart_pet']``) and record the applied shift."""
    heart_pet, shift, gain = align_heart_to_pet(vol.suv, org.masks["heart"], org.aux["liver"], vol.spacing)
    org.aux["heart_pet"] = heart_pet
    org.details["heart_pet_shift_mm"] = [round(v, 1) for v in shift]
    org.details["heart_pet_gain"] = round(gain, 3)
    if float(np.linalg.norm(shift)) > 10.0:
        org.flags.append("heart_pet_ct_shift_gt10mm")
    return org


def organs_from_groups(g: dict[str, np.ndarray], vol: VisitVolumes, source: str,
                       flags: Sequence[str] = ()) -> OrganSet:
    sp = vol.spacing
    if vol.ct is not None and vol.ct_coverage is not None:
        body = body_from_ct(vol.ct, vol.ct_coverage, vol.suv, sp)
    else:
        body = body_from_pet(vol.suv, sp)
    lung_left, lung_right, heart = g["lung_left"], g["lung_right"], g["heart"]
    exclude = g["bone"] | g["spinal_canal"] | g["paraspinal"] | g["abdominal_organs"]
    central = g["great_vessels"] | g["esophagus"] | g["trachea"]
    med = mediastinum_from_masks(lung_left, lung_right, heart, central, exclude, body, sp)
    masks = {"lung_left": lung_left & body, "lung_right": lung_right & body, "heart": heart & body,
             "mediastinum": med, "body": body}
    aux = {k: g[k] for k in ("liver", "aorta", "great_vessels", "systemic_veins", "arteries_pulmonary_veins",
                             "esophagus", "trachea", "bone", "vertebrae", "spinal_canal", "paraspinal",
                             "abdominal_organs", "brain", "thyroid")}
    return add_pet_heart(OrganSet(masks=masks, aux=aux, source=source, flags=list(flags)), vol)


def organs_from_ct_threshold(vol: VisitVolumes) -> OrganSet:
    """Fallback without labels: HU lungs, geometric heart and mediastinum, CT bone."""
    assert vol.ct is not None and vol.ct_coverage is not None
    sp = vol.spacing
    body = body_from_ct(vol.ct, vol.ct_coverage, vol.suv, sp)
    left, right = lungs_from_ct(vol.ct, body, vol.ct_coverage, sp)
    heart = heart_from_geometry(left, right, body, sp, vol.ct)
    bone = (vol.ct > 250.0) & body
    med = mediastinum_from_masks(left, right, heart, np.zeros_like(body), bone, body, sp)
    empty = np.zeros_like(body)
    aux = {"liver": empty, "aorta": empty, "great_vessels": empty, "systemic_veins": empty,
           "arteries_pulmonary_veins": empty, "esophagus": empty, "trachea": empty,
           "bone": bone, "vertebrae": empty, "spinal_canal": empty, "paraspinal": empty,
           "abdominal_organs": empty, "brain": empty, "thyroid": empty}
    org = OrganSet(masks={"lung_left": left, "lung_right": right, "heart": heart, "mediastinum": med,
                          "body": body}, aux=aux, source="ct_threshold", flags=["organs_ct_threshold"])
    return add_pet_heart(org, vol)


@dataclass(frozen=True)
class Atlas:
    """A visit with TotalSegmentator labels usable as a registration atlas."""

    patient_id: str
    visit: str
    nifti_dir: str
    mask_dir: str
    z_extent_mm: float


def atlas_pool(paths: Paths) -> list[Atlas]:
    pool = []
    for tsj in sorted(paths.masks.glob(f"*/*/{TOTALSEG_META}")):
        meta = _read_json(tsj)
        md = tsj.parent
        nd = paths.nifti / md.parent.name / md.name
        if not meta or meta.get("status") != "ok" or not (md / TOTALSEG_FILE).exists():
            continue
        if not (nd / "pet_suv.nii.gz").exists():
            continue
        nmeta = _read_json(nd / "meta.json") or {}
        if meta.get("inputs", {}).get("convert_created") != nmeta.get("created"):
            continue
        geom = (nmeta.get("pet") or {}).get("geometry") or {}
        try:
            zext = float(geom["size"][2]) * float(geom["spacing"][2])
        except (KeyError, IndexError, TypeError):
            zext = float("nan")
        pool.append(Atlas(md.parent.name, md.name, str(nd), str(md), zext))
    return pool


def choose_atlases(pool: Sequence[Atlas], patient_id: str, visit: str, z_extent_mm: float, k: int = 3,
                   allow_same_patient: bool = True) -> list[Atlas]:
    """The same patient's other visit if labelled, otherwise ``k`` visits with the closest scan range."""
    others = [a for a in pool if not (a.patient_id == patient_id and a.visit == visit)]
    if allow_same_patient:
        same = [a for a in others if a.patient_id == patient_id]
        if same:
            return same[:1]
    cands = [a for a in others if a.patient_id != patient_id]
    cands.sort(key=lambda a: (abs(a.z_extent_mm - z_extent_mm) if np.isfinite(a.z_extent_mm) else 1e9,
                              a.patient_id, a.visit))
    return cands[:k]


def organs_from_atlases(vol: VisitVolumes, atlases: Sequence[Atlas]) -> OrganSet:
    """Organ masks transferred from labelled visits by affine PET-to-PET registration and majority vote."""
    fixed = _registration_image(vol.suv, vol.ref)
    votes: dict[str, np.ndarray] = {}
    used = []
    for a in atlases:
        apet = to_processing_grid(sitk.ReadImage(str(Path(a.nifti_dir) / "pet_suv.nii.gz"), sitk.sitkFloat32))
        moving = _registration_image(np.clip(sitk.GetArrayFromImage(apet), 0, None), apet)
        try:
            tx, metric = register_pet_affine(fixed, moving)
        except RuntimeError as exc:
            log.warning("atlas registration %s %s failed: %s", a.patient_id, a.visit, exc)
            continue
        lab_on_atlas = sitk.Resample(sitk.ReadImage(str(Path(a.mask_dir) / TOTALSEG_FILE)), apet,
                                     sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        lab = sitk.GetArrayFromImage(sitk.Resample(lab_on_atlas, vol.ref, tx, sitk.sitkNearestNeighbor, 0,
                                                   sitk.sitkUInt8))
        for name, m in group_masks(lab).items():
            votes[name] = votes.get(name, np.zeros(m.shape, dtype=np.uint8)) + m.astype(np.uint8)
        used.append({"patient_id": a.patient_id, "visit": a.visit, "metric": round(metric, 5)})
    if not used:
        raise RuntimeError("no atlas could be registered")
    need = len(used) // 2 + 1
    g = {name: v >= need for name, v in votes.items()}
    if vol.ct is not None and vol.ct_coverage is not None:
        # Refine transferred lungs with the visit's own CT where it is available.
        body = body_from_ct(vol.ct, vol.ct_coverage, vol.suv, vol.spacing)
        hu_lungs = (vol.ct < -400.0) & body & vol.ct_coverage
        near = dilate_mm(g["lung_left"] | g["lung_right"], 15.0, vol.spacing)
        lungs = fill_holes_slicewise(hu_lungs & near) & (vol.ct < -200.0)
        dl = ndimage.distance_transform_edt(~g["lung_left"], sampling=vol.spacing) if g["lung_left"].any() else None
        dr = ndimage.distance_transform_edt(~g["lung_right"], sampling=vol.spacing) if g["lung_right"].any() else None
        if dl is not None and dr is not None:
            g["lung_left"], g["lung_right"] = lungs & (dl <= dr), lungs & (dl > dr)
    org = organs_from_groups(g, vol, "atlas_registration", ["organs_atlas_registration"])
    org.details["atlases"] = used
    return org


# --------------------------------------------------------------------------- references
@dataclass
class Reference:
    """Background reference uptake and the derived PERCIST-style measurability threshold."""

    kind: str
    mean: float
    sd: float
    n_voxels: int
    threshold: float
    clamped: bool
    bloodpool_mean: float
    bloodpool_sd: float


def liver_reference(suv: np.ndarray, liver: np.ndarray, spacing: Sequence[float],
                    radius_mm: float = 15.0) -> tuple[float, float, int] | None:
    """Mean and SD of SUV in a 3-cm sphere centred at the deepest point of the liver."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    if liver.sum() * vox_ml < 100.0:
        return None
    depth = ndimage.distance_transform_edt(liver, sampling=spacing)
    c = tuple(int(v) for v in np.unravel_index(int(np.argmax(depth)), depth.shape))
    sl = _box(c, [int(np.ceil(radius_mm / s)) for s in spacing], liver.shape)
    zz, yy, xx = np.meshgrid(*[(np.arange(q.start, q.stop) - ci) * s for q, ci, s in zip(sl, c, spacing)],
                             indexing="ij")
    region = ((zz ** 2 + yy ** 2 + xx ** 2) <= radius_mm ** 2) & liver[sl]
    vals = suv[sl][region]
    if vals.size < 10:
        return None
    return float(vals.mean()), float(vals.std(ddof=1)), int(vals.size)


def bloodpool_reference(suv: np.ndarray, aorta: np.ndarray, mediastinum: np.ndarray, lungs: np.ndarray,
                        spacing: Sequence[float]) -> tuple[str, float, float, int] | None:
    """Blood-pool uptake (median and MAD-based SD) in the aortic lumen within the lung extent.

    Voxels at least 4 mm inside the aorta label are used; without an aorta a
    robust estimate from the central mediastinum is returned.
    """
    zs = np.where(lungs.any(axis=(1, 2)))[0]
    zmask = np.zeros(suv.shape[0], dtype=bool)
    if zs.size:
        zmask[zs.min():zs.max() + 1] = True
    if aorta.any():
        core = (ndimage.distance_transform_edt(aorta, sampling=spacing) >= 4.0) & zmask[:, None, None]
        if core.sum() >= 20:
            # Median and MAD-based SD: robust to tumour abutting or mislabelled as aorta.
            v = suv[core]
            med = float(np.median(v))
            return "aorta", med, float(np.median(np.abs(v - med))) * 1.4826, int(v.size)
    if mediastinum.any():
        core = erode_mm(mediastinum, 5.0, spacing)
        v = suv[core] if core.sum() >= 50 else suv[mediastinum]
        if v.size >= 20:
            v = v[v <= np.percentile(v, 90)]
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med))) * 1.4826
            return "mediastinum_estimate", med, mad, int(v.size)
    return None


def compute_reference(suv: np.ndarray, organs: OrganSet, spacing: Sequence[float],
                      params: SegmentationParams) -> Reference:
    lungs = organs.masks["lung_left"] | organs.masks["lung_right"]
    bp = bloodpool_reference(suv, organs.aux["aorta"], organs.masks["mediastinum"], lungs, spacing)
    bp_kind, bp_mean, bp_sd, bp_n = bp if bp else ("default", 1.5, 0.3, 0)
    liv = liver_reference(suv, organs.aux["liver"], spacing, params.liver_sphere_radius_mm)
    if liv is not None:
        kind, mean, sd, n = "liver", liv[0], liv[1], liv[2]
        thr = params.percist_liver_factor * mean + params.percist_sd_factor * sd
    else:
        kind, mean, sd, n = bp_kind, bp_mean, bp_sd, bp_n
        thr = params.percist_bloodpool_factor * mean + params.percist_sd_factor * sd
    lo, hi = params.reference_clamp
    clamped = not (lo <= thr <= hi)
    thr = float(min(max(thr, lo), hi))
    return Reference(kind=kind, mean=mean, sd=sd, n_voxels=n, threshold=thr, clamped=clamped,
                     bloodpool_mean=bp_mean, bloodpool_sd=bp_sd)


# --------------------------------------------------------------------------- lesion segmentation
def peak_kernel(spacing: Sequence[float], volume_ml: float = 1.0, subsample: int = 5) -> np.ndarray:
    """Normalised weights of a sphere of ``volume_ml`` (partial-volume weighted voxel overlap)."""
    radius = (3.0 * volume_ml * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    half = [int(np.ceil(radius / s + 0.5)) for s in spacing]
    sub = (np.arange(subsample) + 0.5) / subsample - 0.5
    axes = []
    for h, s in zip(half, spacing):
        centres = np.arange(-h, h + 1) * s
        axes.append((centres[:, None] + sub[None, :] * s))       # (n, subsample)
    z, y, x = axes
    d2 = (z[:, None, None, :, None, None] ** 2 + y[None, :, None, None, :, None] ** 2
          + x[None, None, :, None, None, :] ** 2)
    w = (d2 <= radius ** 2).mean(axis=(3, 4, 5))
    return (w / w.sum()).astype(np.float32)


def suv_peak_map(suv: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Mean SUV in a 1-ml sphere centred at every voxel."""
    return np.clip(signal.fftconvolve(suv, kernel, mode="same"), 0.0, None).astype(np.float32)


def _local_mean(arr: np.ndarray, center: Sequence[int], kernel: np.ndarray) -> float:
    """Kernel-weighted mean of ``arr`` around ``center`` (kernel truncated at the volume border)."""
    half = [k // 2 for k in kernel.shape]
    sl = tuple(slice(max(0, c - h), min(n, c + h + 1)) for c, h, n in zip(center, half, arr.shape))
    ksl = tuple(slice(s.start - (c - h), s.stop - (c - h)) for s, c, h in zip(sl, center, half))
    w = kernel[ksl]
    return float((arr[sl] * w).sum() / max(w.sum(), 1e-12))


def _seed_points(peak: np.ndarray, allowed: np.ndarray, threshold: float,
                 footprint: np.ndarray) -> list[tuple[int, int, int]]:
    """Local maxima of ``peak`` at or above ``threshold`` inside ``allowed`` (one per plateau), hottest first."""
    mx = ndimage.maximum_filter(peak, footprint=footprint, mode="nearest")
    cand = (peak >= mx) & allowed & (peak >= threshold)
    lab, n = ndimage.label(cand, structure=_structure26())
    if n == 0:
        return []
    pos = ndimage.maximum_position(peak, lab, index=np.arange(1, n + 1))
    return sorted({tuple(int(v) for v in p) for p in pos}, key=lambda p: -float(peak[p]))


def _box(center: Sequence[int], radius_vox: Sequence[int], shape: Sequence[int]) -> tuple[slice, ...]:
    return tuple(slice(max(0, c - r), min(s, c + r + 1)) for c, r, s in zip(center, radius_vox, shape))


@dataclass
class SeedContour:
    """Region grown from one seed at the background-corrected adaptive threshold."""

    seed: tuple[int, int, int]
    box: tuple[slice, ...]
    mask: np.ndarray                    # boolean, shape of ``box``
    suvmax: float
    background: float
    threshold: float


def adaptive_region(suv: np.ndarray, seed: tuple[int, int, int], eligible: np.ndarray, body: np.ndarray,
                    spacing: Sequence[float], params: SegmentationParams, floor: float, hot_level: float,
                    owner: np.ndarray | None = None) -> SeedContour | None:
    """Contour of the lesion containing ``seed``.

    SUVmax is the maximum of eligible voxels within ``seed_max_radius_mm`` of the
    seed; the background is the median SUV of body voxels below ``hot_level`` in a
    spherical shell (``background_shell_mm``) around the seed.  The contour is the
    26-connected component, grown from the hottest voxel, of eligible voxels at or
    above ``background + adaptive_fraction x (SUVmax - background)`` (never below
    ``floor``) within ``adaptive_radius_mm``.  Voxels already assigned to another
    seed (``owner > 0``) are not available.
    """
    rv = [int(np.ceil(params.adaptive_radius_mm / s)) for s in spacing]
    sl = _box(seed, rv, suv.shape)
    sub = suv[sl]
    ok = eligible[sl]
    if owner is not None:
        ok = ok & (owner[sl] == 0)
    zz, yy, xx = np.meshgrid(*[(np.arange(s.start, s.stop) - c) * sp for s, c, sp in zip(sl, seed, spacing)],
                             indexing="ij")
    dist = np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)
    near = (dist <= params.seed_max_radius_mm) & ok
    if not near.any():
        return None
    smax = float(sub[near].max())
    r0, r1 = params.background_shell_mm
    shell = (dist >= r0) & (dist <= r1) & body[sl] & (sub < hot_level)
    bg = float(np.median(sub[shell])) if shell.sum() >= 10 else floor
    bg = min(bg, smax)
    thr = max(bg + params.adaptive_fraction * (smax - bg), floor)
    m = (sub >= thr) & ok & (dist <= params.adaptive_radius_mm)
    hot = np.argwhere(near & m)
    if hot.size == 0:
        return None
    lab, _ = ndimage.label(m, structure=_structure26())
    best = hot[int(np.argmax(sub[tuple(hot.T)]))]
    k = lab[tuple(best)]
    return SeedContour(seed=tuple(int(v) for v in seed), box=sl, mask=lab == k, suvmax=smax, background=bg,
                       threshold=float(thr))


def _saddle_merge(ws: np.ndarray, peak: np.ndarray, ratio: float,
                  classes: dict[int, int] | None = None) -> np.ndarray:
    """Merge watershed regions whose separating saddle is high relative to the lower of their peaks.

    Regions of different ``classes`` (e.g. physiological versus candidate
    seeds) are never merged.
    """
    ids = np.unique(ws[ws > 0])
    if ids.size <= 1:
        return ws
    top = {int(i): float(peak[ws == i].max()) for i in ids}
    saddles: dict[tuple[int, int], float] = {}
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis] = slice(0, -1)
        b[axis] = slice(1, None)
        la, lb = ws[tuple(a)], ws[tuple(b)]
        m = (la != lb) & (la > 0) & (lb > 0)
        if not m.any():
            continue
        v = np.minimum(peak[tuple(a)][m], peak[tuple(b)][m])
        lo, hi = np.minimum(la[m], lb[m]), np.maximum(la[m], lb[m])
        df = pd.DataFrame({"lo": lo, "hi": hi, "v": v}).groupby(["lo", "hi"])["v"].max()
        for (p, q), val in df.items():
            key = (int(p), int(q))
            saddles[key] = max(saddles.get(key, -np.inf), float(val))
    parent = {i: i for i in top}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    peak_of = dict(top)
    for (p, q), val in sorted(saddles.items(), key=lambda kv: -kv[1]):
        rp, rq = find(p), find(q)
        if rp == rq:
            continue
        if classes is not None and classes.get(rp, 0) != classes.get(rq, 0):
            continue
        if val >= ratio * min(peak_of[rp], peak_of[rq]):
            parent[rq] = rp
            peak_of[rp] = max(peak_of[rp], peak_of[rq])
    lut = np.zeros(int(ws.max()) + 1, dtype=ws.dtype)
    for i in top:
        lut[i] = find(i)
    return lut[ws]


def split_instances(cand: np.ndarray, peak: np.ndarray, seeds: Sequence[tuple[int, int, int]],
                    ratio: float, seed_classes: Sequence[int] | None = None) -> np.ndarray:
    """Connected components of ``cand``, split at SUV valleys between distinct seeds.

    ``seed_classes`` (one integer per seed) prevents merging of regions grown
    from seeds of different classes.
    """
    from skimage.segmentation import watershed

    lab, n = ndimage.label(cand, structure=_structure26())
    out = np.zeros(cand.shape, dtype=np.int32)
    if n == 0:
        return out
    cls = list(seed_classes) if seed_classes is not None else [0] * len(seeds)
    seeds_by_comp: dict[int, list[tuple[tuple[int, int, int], int]]] = {}
    for s, c in zip(seeds, cls):
        k = int(lab[s])
        if k:
            seeds_by_comp.setdefault(k, []).append((s, c))
    nxt = 1
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == k
        ss = seeds_by_comp.get(k, [])
        if len(ss) <= 1:
            out[sl][comp] = nxt
            nxt += 1
            continue
        markers = np.zeros(comp.shape, dtype=np.int32)
        classes: dict[int, int] = {}
        for j, (s, c) in enumerate(ss, start=1):
            markers[tuple(q - o.start for q, o in zip(s, sl))] = j
            classes[j] = c
        ws = watershed(-peak[sl], markers=markers, mask=comp)
        ws = _saddle_merge(ws, peak[sl], ratio, classes)
        for j in np.unique(ws[ws > 0]):
            out[sl][ws == j] = nxt
            nxt += 1
    return out


# --------------------------------------------------------------------------- central read
#: Scale applied to central-read SUVs by PET quantification mode.  For Philips series
#: quantified with the vendor's private SUV factor the lesion-evaluation form records
#: SUVmax and SUVpeak on half the scale of the image (and of the site reads); volumes
#: and counts are unaffected.
FORM_SUV_SCALE_BY_MODE: dict[str, float] = {"philips_suv_factor": 2.0}

#: Lesion-evaluation form columns of ``clinical.parquet`` per visit.
FORM_COLUMNS: dict[str, dict[str, str]] = {
    "pre": {"review": "le_pre_review", "suvmax": "le_pre_suvmax", "suvpeak": "le_pre_suvpeak",
            "n_lesions": "le_pre_n_lesions", "mtv_ml": "le_pre_mtv"},
    "post": {"review": "le_post_review", "suvmax": "le_post_suvmax", "suvpeak": "le_post_suvpeak",
             "n_lesions": "le_post_n_lesions", "n_new_lesions": "le_post_n_new_lesions",
             "mtv_ml": "le_post_mtv", "new_mtv_ml": "le_post_new_mtv"},
}


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


@dataclass(frozen=True)
class CentralRead:
    """Central lesion-evaluation read of one visit, with SUVs on the image scale."""

    visit: str
    suvmax: float | None
    suvpeak: float | None
    n_lesions: float | None
    n_new_lesions: float | None
    mtv_ml: float | None
    new_mtv_ml: float | None
    suv_scale: float
    form_suvmax: float | None
    form_suvpeak: float | None

    @classmethod
    def from_form(cls, visit: str, form: dict[str, Any] | None, suv_mode: str | None) -> "CentralRead | None":
        """Read from raw form values (keys of ``FORM_COLUMNS``); ``None`` without a reviewed read."""
        if not form or _num(form.get("review")) != 1:
            return None
        smax, speak, n = _num(form.get("suvmax")), _num(form.get("suvpeak")), _num(form.get("n_lesions"))
        if smax is None and n is None:
            return None
        scale = FORM_SUV_SCALE_BY_MODE.get(str(suv_mode), 1.0)
        return cls(visit=visit, suvmax=None if smax is None else smax * scale,
                   suvpeak=None if speak is None else speak * scale, n_lesions=n,
                   n_new_lesions=_num(form.get("n_new_lesions")), mtv_ml=_num(form.get("mtv_ml")),
                   new_mtv_ml=_num(form.get("new_mtv_ml")), suv_scale=scale, form_suvmax=smax,
                   form_suvpeak=speak)

    @property
    def negative(self) -> bool:
        """The read reports no residual lesion (no lesion counted or SUVmax 0)."""
        return self.n_lesions == 0 or self.suvmax == 0 or (self.suvmax is None and not self.n_lesions)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "negative": self.negative}


def load_form_reads(paths: Paths) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, str]]:
    """Raw lesion-evaluation form values per ``(patient_id, visit)`` and the partition of every patient.

    Only form and partition columns of ``clinical.parquet`` are read.
    """
    path = paths.derived / "clinical.parquet"
    if not path.exists():
        return {}, {}
    cols = ["patient_id", "partition"] + sorted({c for m in FORM_COLUMNS.values() for c in m.values()})
    import pyarrow.parquet as pq

    available = set(pq.read_schema(path).names)
    df = pd.read_parquet(path, columns=[c for c in cols if c in available])
    reads: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in df.to_dict(orient="records"):
        for visit, m in FORM_COLUMNS.items():
            vals = {k: _num(rec.get(c)) for k, c in m.items()}
            if vals.get("review") == 1:
                reads[(str(rec["patient_id"]), visit)] = vals
    partitions = {str(p): str(q) for p, q in zip(df["patient_id"], df.get("partition", pd.Series(dtype=str)))}
    return reads, partitions


# --------------------------------------------------------------------------- candidates
def rule_seed_level(ref: Reference, params: SegmentationParams) -> float:
    """Seed threshold: max(``seed_suv_min``, blood-pool mean + ``seed_bloodpool_sd`` x SD)."""
    return float(max(params.seed_suv_min, ref.bloodpool_mean + params.seed_bloodpool_sd * ref.bloodpool_sd))


def thoracic_search_region(organs: OrganSet, spacing: Sequence[float]) -> np.ndarray:
    """Thoracic cavity in which lesions are sought.

    On every axial slice containing lung, the in-plane convex hull of both lungs
    (lung parenchyma, hila and the mediastinal nodal compartment between them);
    together with the lung and mediastinum masks, restricted to the body.  The
    chest wall outside the pleural cavity, bone (vertebral marrow, ribs,
    sternum), spinal canal, paraspinal muscle, liver, abdominal organs, brain and
    thyroid are excluded.
    """
    from skimage.morphology import convex_hull_image

    m, aux = organs.masks, organs.aux
    lungs = m["lung_left"] | m["lung_right"]
    min_vox = max(3, int(round(100.0 / (spacing[1] * spacing[2]))))
    cavity = np.zeros_like(lungs, dtype=bool)
    for z in np.where(lungs.sum(axis=(1, 2)) >= min_vox)[0]:
        cavity[z] = convex_hull_image(lungs[z])
    cavity |= lungs | m["mediastinum"]
    cavity &= m["body"]
    empty = np.zeros_like(cavity)
    forbidden = empty.copy()
    for k in ("liver", "abdominal_organs", "brain", "thyroid", "bone", "vertebrae", "spinal_canal", "paraspinal"):
        forbidden |= aux.get(k, empty)
    return cavity & ~forbidden


def heart_pet_plausible(organs: OrganSet, params: SegmentationParams) -> bool:
    """Whether the PET-aligned heart lies within respiratory displacement limits of the CT heart."""
    shift = organs.details.get("heart_pet_shift_mm") or (0.0, 0.0, 0.0)
    return all(abs(float(v)) <= lim for v, lim in zip(shift, params.heart_pet_max_shift_mm))


def pet_heart(organs: OrganSet, params: SegmentationParams) -> np.ndarray:
    """PET-aligned heart used for exclusion: the CT heart when the alignment shift is implausible.

    The alignment maximises uptake inside the shifted mask and can be drawn onto a
    hot tumour next to the heart; shifts beyond ``heart_pet_max_shift_mm`` (z, y, x)
    are not attributed to respiration.
    """
    m = organs.masks["heart"]
    return organs.aux.get("heart_pet", m) if heart_pet_plausible(organs, params) else m


@dataclass
class CandidateSet:
    """All lesion candidates of a visit with their exclusion reasons."""

    labels: np.ndarray                  # int32 candidate instance labels (record ``id``)
    records: list[dict[str, Any]]
    reference: Reference
    seed_level: float
    rule_level: float
    search: np.ndarray
    n_seeds: int
    voxel_ml: float


def generate_candidates(vol: VisitVolumes, organs: OrganSet, params: SegmentationParams = DEFAULT_PARAMS,
                        seed_level: float | None = None, reference: Reference | None = None,
                        min_contrast: float | None = None) -> CandidateSet:
    """Seeded adaptive-threshold lesion candidates in the thoracic search region.

    1. Seeds: local SUV maxima (``seed_separation_mm`` neighbourhood) of eligible
       voxels at or above the seed level (default :func:`rule_seed_level`).
       Eligible voxels lie in :func:`thoracic_search_region`, outside the heart
       interior (CT heart and PET-aligned heart, see :func:`pet_heart`, eroded by
       ``heart_interior_margin_mm``); inside the heart, great vessels (aorta,
       pulmonary veins, venae cavae, supra-aortic vessels) and oesophagus only
       voxels at or above the seed level are eligible.
    2. Contours: seeds are processed from the hottest down; a seed inside the
       contour of a hotter seed joins that contour, otherwise it grows its own
       (:func:`adaptive_region`) from voxels not yet assigned.
    3. Splitting: a contour holding several seeds is split by a watershed of the
       SUVpeak map; neighbouring regions whose separating saddle reaches
       ``merge_saddle_ratio`` of the lower peak are merged again.
    4. Exclusion reasons are recorded per candidate (:func:`_candidate_reasons`,
       :func:`_physiological_tail_rule`, :func:`_symmetric_hilar_rule`).

    All filtering runs on the bounding box of the search region plus the
    background-shell margin; ``min_contrast`` overrides ``params.min_contrast``.
    """
    ref = reference or compute_reference(vol.suv, organs, vol.spacing, params)
    rule_level = rule_seed_level(ref, params)
    level = rule_level if seed_level is None else float(seed_level)
    search_full = thoracic_search_region(organs, vol.spacing)
    full = np.zeros(vol.suv.shape, dtype=np.int32)
    if not search_full.any():
        return CandidateSet(labels=full, records=[], reference=ref, seed_level=level, rule_level=rule_level,
                            search=search_full, n_seeds=0, voxel_ml=vol.voxel_ml)
    # All filtering runs on the bounding box of the search region plus the background-shell margin.
    margin = params.background_shell_mm[1] + params.seed_max_radius_mm
    box = _bounding_box(search_full, [int(np.ceil(margin / s)) for s in vol.spacing])
    labels, records, n_seeds = _candidates_in_box(_crop_volumes(vol, box), _crop_organs(organs, box),
                                                  search_full[box], ref, level, params, min_contrast,
                                                  offset=[b.start for b in box], full_shape=vol.suv.shape)
    full[box] = labels
    return CandidateSet(labels=full, records=records, reference=ref, seed_level=level, rule_level=rule_level,
                        search=search_full, n_seeds=n_seeds, voxel_ml=vol.voxel_ml)


def _bounding_box(mask: np.ndarray, margin_vox: Sequence[int]) -> tuple[slice, ...]:
    idx = np.argwhere(mask)
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    return tuple(slice(max(0, int(a) - m), min(n, int(b) + m + 1))
                 for a, b, m, n in zip(lo, hi, margin_vox, mask.shape))


def _crop_volumes(vol: VisitVolumes, box: tuple[slice, ...]) -> VisitVolumes:
    """Sub-volume of ``vol`` (the processing grid keeps its physical placement)."""
    size = [int(b.stop - b.start) for b in box][::-1]
    index = [int(b.start) for b in box][::-1]
    ref = sitk.RegionOfInterest(vol.ref, size=size, index=index)
    return VisitVolumes(pet_img=ref, ref=ref, suv=vol.suv[box],
                        ct=None if vol.ct is None else vol.ct[box],
                        ct_coverage=None if vol.ct_coverage is None else vol.ct_coverage[box], spacing=vol.spacing)


def _crop_organs(organs: OrganSet, box: tuple[slice, ...]) -> OrganSet:
    return OrganSet(masks={k: v[box] for k, v in organs.masks.items()}, aux={k: v[box] for k, v in organs.aux.items()},
                    source=organs.source, flags=list(organs.flags), details=dict(organs.details))


def _candidates_in_box(vol: VisitVolumes, organs: OrganSet, search: np.ndarray, ref: Reference, level: float,
                       params: SegmentationParams, min_contrast: float | None, *, offset: Sequence[int],
                       full_shape: Sequence[int]) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Candidate labels and records inside a sub-volume (records carry full-volume voxel indices)."""
    from skimage.segmentation import watershed

    sp = vol.spacing
    suv = vol.suv
    m, aux = organs.masks, organs.aux
    empty = np.zeros(suv.shape, dtype=bool)
    heart_pet = pet_heart(organs, params)
    heart = m["heart"] | heart_pet
    heart_interior = (erode_mm(m["heart"], params.heart_interior_margin_mm, sp)
                      | erode_mm(heart_pet, params.heart_interior_margin_mm, sp))
    vessels = aux.get("great_vessels", empty)
    eso = aux.get("esophagus", empty)
    physiologic = heart | vessels | eso
    eligible = search & ~heart_interior & (~physiologic | (suv >= level))
    kernel = peak_kernel(sp, params.peak_volume_ml)
    peak = suv_peak_map(suv, kernel)
    footprint = ball_offsets(params.seed_separation_mm, sp)
    seeds = _seed_points(np.where(eligible, suv, 0.0).astype(np.float32), eligible, level, footprint)
    floor = max(ref.bloodpool_mean, 1.0)

    owner = np.zeros(suv.shape, dtype=np.int32)
    contours: dict[int, SeedContour] = {}
    seeds_of: dict[int, list[tuple[int, int, int]]] = {}
    for s in seeds:
        k = int(owner[s])
        if k:
            seeds_of[k].append(s)
            continue
        c = adaptive_region(suv, s, eligible, m["body"], sp, params, floor, level, owner=owner)
        if c is None:
            continue
        kid = len(contours) + 1
        owner[c.box][c.mask] = kid
        contours[kid] = c
        seeds_of[kid] = [s]

    labels = np.zeros(suv.shape, dtype=np.int32)
    origin: dict[int, int] = {}
    nxt = 1
    for kid, c in contours.items():
        region = owner[c.box] == kid
        ss = seeds_of[kid]
        if len(ss) == 1:
            labels[c.box][region] = nxt
            origin[nxt] = kid
            nxt += 1
            continue
        markers = np.zeros(region.shape, dtype=np.int32)
        for j, s in enumerate(ss, start=1):
            markers[tuple(q - o.start for q, o in zip(s, c.box))] = j
        ws = watershed(-peak[c.box], markers=markers, mask=region)
        ws = _saddle_merge(ws, peak[c.box], params.merge_saddle_ratio)
        for j in np.unique(ws[ws > 0]):
            labels[c.box][ws == j] = nxt
            origin[nxt] = kid
            nxt += 1

    structures = {"heart": heart, "great_vessels": vessels, "systemic_veins": aux.get("systemic_veins", empty),
                  "arteries_pulmonary_veins": aux.get("arteries_pulmonary_veins", empty),
                  "esophagus": eso, "bone": aux.get("bone", empty),
                  "lung_left": m["lung_left"], "lung_right": m["lung_right"], "mediastinum": m["mediastinum"],
                  "trachea": aux.get("trachea", empty)}
    # Physiological uptake that no candidate can contain (heart interior, bone, liver, abdominal organs).
    excluded_uptake = ((physiologic | aux.get("bone", empty) | aux.get("liver", empty)
                        | aux.get("abdominal_organs", empty) | heart_interior) & ~eligible)
    lx = vol.index_to_physical(ndimage.center_of_mass(m["lung_left"]))[0] if m["lung_left"].any() else None
    rx = vol.index_to_physical(ndimage.center_of_mass(m["lung_right"]))[0] if m["lung_right"].any() else None
    if lx is not None and rx is not None:
        mid_x = 0.5 * (lx + rx)
    else:
        mid_x = float(vol.index_to_physical(ndimage.center_of_mass(m["body"]))[0])
    records: list[dict[str, Any]] = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        r = labels[sl] == k
        c = contours[origin[k]]
        rec = _candidate_record(vol, r, sl, peak, kernel, structures, excluded_uptake, mid_x, params, labels, k)
        for key in ("peak_voxel_zyx", "centroid_voxel_zyx"):
            rec[key] = [type(v)(v + o) for v, o in zip(rec[key], offset)]
        rec["touches_fov_edge"] = bool(any(s.start + o == 0 or s.stop + o == n
                                           for s, o, n in zip(sl, offset, full_shape)))
        rec.update(id=k, background=_f(c.background), contour_threshold=_f(c.threshold),
                   contrast=_f((rec["suvmax"] or 0.0) / max(c.background, 0.1)))
        rec["reasons"] = _candidate_reasons(rec, level, params,
                                            params.min_contrast if min_contrast is None else min_contrast, ref)
        records.append(rec)
    _physiological_tail_rule(records)
    _symmetric_hilar_rule(records, params)
    for rec in records:
        rec.pop("hotter_neighbours", None)
    return labels, records, len(seeds)


PHYSIOLOGICAL_REASONS = ("heart_myocardium", "great_vessel_bloodpool", "esophagus_physiologic", "bone_marrow",
                         "brown_fat_density")


def _physiological_tail_rule(records: list[dict[str, Any]]) -> None:
    """Reject candidates whose maximum touches hotter uptake of a candidate rejected as physiological."""
    by_id = {r["id"]: r for r in records}
    for r in records:
        if "tail_of_physiological_uptake" in r["reasons"]:
            continue
        if any(set(by_id[n]["reasons"]) & set(PHYSIOLOGICAL_REASONS) for n in r.get("hotter_neighbours", ())
               if n in by_id):
            r["reasons"].append("tail_of_physiological_uptake")


def _candidate_record(vol: VisitVolumes, r: np.ndarray, sl: tuple[slice, ...], peak: np.ndarray,
                      kernel: np.ndarray, structures: dict[str, np.ndarray], excluded_uptake: np.ndarray,
                      mid_x: float, params: SegmentationParams, labels: np.ndarray, k: int) -> dict[str, Any]:
    """Uptake, volume, position and CT statistics of one candidate region ``r`` (inside box ``sl``)."""
    suv = vol.suv
    vals = suv[sl][r]
    n = int(r.sum())
    vol_ml = n * vol.voxel_ml
    suvmax = float(vals.max())
    suvmean = float(vals.mean())
    pk_local = np.unravel_index(int(np.argmax(np.where(r, suv[sl], -np.inf))), r.shape)
    pk = tuple(int(a + b.start) for a, b in zip(pk_local, sl))
    com = ndimage.center_of_mass(r)
    com = tuple(c + s.start for c, s in zip(com, sl))
    phys = vol.index_to_physical(com)
    frac = {name: float(mk[sl][r].mean()) for name, mk in structures.items()}
    # Hotter excluded uptake touching the candidate's maximum: the candidate is the tail of that uptake.
    nb = _box(pk, (1, 1, 1), suv.shape)
    hotter = suv[nb] > suvmax
    tail = bool((excluded_uptake[nb] & hotter).any())
    neighbours = labels[nb][hotter]
    hotter_neighbours = sorted({int(v) for v in neighbours if v and v != k})
    ct_mean = ct_peak = None
    if vol.ct is not None and vol.ct_coverage is not None and vol.ct_coverage[sl][r].mean() >= 0.5:
        ct_mean = float(vol.ct[sl][r].mean())
        ct_peak = _local_mean(vol.ct, pk, kernel)
    lung_frac = frac["lung_left"] + frac["lung_right"]
    if lung_frac >= 0.5:
        compartment = "lung"
    elif frac["mediastinum"] >= 0.5:
        compartment = "mediastinum"
    else:
        compartment = "hilar_or_interface"
    offset = float(phys[0] - mid_x)
    return {
        "volume_ml": _f(vol_ml), "suvmax": _f(suvmax), "suvpeak": _f(float(peak[sl][r].max())),
        "suvmean": _f(suvmean), "tlg": _f(suvmean * vol_ml), "n_voxels": n,
        "peak_voxel_zyx": [int(v) for v in pk],
        "centroid_voxel_zyx": [round(float(c), 2) for c in com],
        "centroid_mm_xyz": [round(float(c), 2) for c in phys],
        "midline_offset_mm": round(offset, 1),
        "laterality": _side(offset, params.midline_tolerance_mm),
        "compartment": compartment,
        "ct_mean_hu": _f(ct_mean, 1), "ct_peak_hu": _f(ct_peak, 1),
        "overlap": {kk: round(v, 3) for kk, v in frac.items() if v > 0},
        "tail_of_physiological_uptake": tail,
        "hotter_neighbours": hotter_neighbours,
        "touches_fov_edge": bool(any(s.start == 0 or s.stop == d for s, d in zip(sl, suv.shape))),
    }


def _candidate_reasons(rec: dict[str, Any], seed_level: float, params: SegmentationParams,
                       min_contrast: float, ref: Reference) -> list[str]:
    """Exclusion reasons of a candidate (empty list: the candidate is a lesion under the generic rule).

    ``volume_below_minimum`` (< ``min_volume_ml``); ``below_seed_threshold``;
    ``low_contrast_diffuse_uptake`` (SUVmax / background < ``min_contrast``);
    ``heart_myocardium`` (>= ``overlap_fraction`` inside the CT or PET-aligned
    heart); ``great_vessel_bloodpool`` (>= ``overlap_fraction`` inside systemic
    veins, or inside arteries / pulmonary veins with SUVmax below blood-pool mean
    + ``arterial_bloodpool_sd`` x SD); ``esophagus_physiologic``; ``bone_marrow``
    (bone labels or mean CT > ``bone_hu``); ``tail_of_physiological_uptake``
    (hotter excluded uptake touches the candidate's maximum); ``air`` (mean CT <
    ``air_hu``); ``brown_fat_density`` (CT at the peak and mean CT below ``fat_hu``
    outside the lungs).
    """
    ov = rec["overlap"]
    reasons: list[str] = []
    if (rec["volume_ml"] or 0.0) < params.min_volume_ml:
        reasons.append("volume_below_minimum")
    if (rec["suvmax"] or 0.0) < seed_level:
        reasons.append("below_seed_threshold")
    if (rec["contrast"] or 0.0) < min_contrast:
        reasons.append("low_contrast_diffuse_uptake")
    if ov.get("heart", 0.0) >= params.overlap_fraction:
        reasons.append("heart_myocardium")
    # Systemic veins (injection route) are excluded at any uptake; arteries and pulmonary veins only with
    # blood-pool-like uptake, since central tumours are often mislabelled as or abut the aorta.
    bloodpool_like = (rec["suvmax"] or 0.0) < ref.bloodpool_mean + params.arterial_bloodpool_sd * ref.bloodpool_sd
    if (ov.get("systemic_veins", 0.0) >= params.overlap_fraction
            or (ov.get("great_vessels", 0.0) >= params.overlap_fraction and bloodpool_like)):
        reasons.append("great_vessel_bloodpool")
    if ov.get("esophagus", 0.0) >= params.overlap_fraction:
        reasons.append("esophagus_physiologic")
    if ov.get("bone", 0.0) >= params.overlap_fraction or (rec["ct_mean_hu"] is not None
                                                          and rec["ct_mean_hu"] > params.bone_hu):
        reasons.append("bone_marrow")
    if rec["tail_of_physiological_uptake"]:
        reasons.append("tail_of_physiological_uptake")
    if rec["ct_mean_hu"] is not None and rec["ct_mean_hu"] < params.air_hu:
        reasons.append("air")
    lung_frac = ov.get("lung_left", 0.0) + ov.get("lung_right", 0.0)
    if (rec["ct_peak_hu"] is not None and rec["ct_peak_hu"] < params.fat_hu and rec["ct_mean_hu"] < params.fat_hu
            and lung_frac < params.fat_max_lung_fraction):
        reasons.append("brown_fat_density")
    return reasons


def _symmetric_hilar_rule(records: list[dict[str, Any]], params: SegmentationParams) -> None:
    """Mark mirror-image pairs of low-grade hilar/mediastinal foci as physiological.

    A pair qualifies when both foci lie outside the lung parenchyma on opposite
    sides of the midline at mirror-image positions (within
    ``symmetric_tolerance_mm`` in every direction), their SUVmax differ by at
    most ``symmetric_suv_ratio``, neither exceeds ``symmetric_max_suv`` and both
    stay below ``symmetric_dominance`` of the hottest remaining candidate.
    """
    live = [r for r in records if not r["reasons"]]
    if len(live) < 3:
        return
    top = max(r["suvmax"] or 0.0 for r in live)
    tol = params.symmetric_tolerance_mm
    pool = [r for r in live if r["compartment"] != "lung" and r["laterality"] != "midline"
            and (r["suvmax"] or 0.0) <= params.symmetric_max_suv
            and (r["suvmax"] or 0.0) < params.symmetric_dominance * top]
    marked: set[int] = set()
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if a["laterality"] == b["laterality"]:
                continue
            pa, pb = a["centroid_mm_xyz"], b["centroid_mm_xyz"]
            mirror = abs(a["midline_offset_mm"] + b["midline_offset_mm"]) <= tol
            if not (mirror and abs(pa[1] - pb[1]) <= tol and abs(pa[2] - pb[2]) <= tol):
                continue
            hi, lo = max(a["suvmax"], b["suvmax"]), min(a["suvmax"], b["suvmax"])
            if lo > 0 and hi / lo <= params.symmetric_suv_ratio:
                marked |= {a["id"], b["id"]}
    for r in live:
        if r["id"] in marked:
            r["reasons"].append("symmetric_hilar_physiologic")


# --------------------------------------------------------------------------- selection rules
def _peak_in(region: np.ndarray | None, rec: dict[str, Any]) -> bool:
    return region is not None and bool(region[tuple(rec["peak_voxel_zyx"])])


def select_pre(cands: CandidateSet, params: SegmentationParams) -> tuple[list[int], dict[str, Any]]:
    """Pre-treatment rule: every unexcluded candidate, at most ``max_lesions`` ranked by TLG."""
    live = sorted((r for r in cands.records if not r["reasons"]), key=lambda r: -(r["tlg"] or 0.0))
    for r in live[params.max_lesions:]:
        r["reasons"].append("beyond_max_lesions")
    return [r["id"] for r in live[:params.max_lesions]], {}


def guided_seed_level(cands_rule_level: float, read: CentralRead, ref: Reference,
                      params: SegmentationParams) -> float:
    """Seed level of the read-guided rule: low enough to seed a lesion at the lower band limit of the read."""
    lo = params.read_band[0]
    level = cands_rule_level
    if read.suvmax:
        level = min(level, lo * read.suvmax)
    return float(max(level, ref.bloodpool_mean))


def select_post_guided(cands: CandidateSet, read: CentralRead, treated: np.ndarray | None,
                       params: SegmentationParams) -> tuple[list[int], dict[str, Any]]:
    """Read-guided post-treatment rule for a read reporting residual disease.

    Candidates must lie in the treated region (peak voxel inside) unless the read
    reports new lesions, in which case focal candidates (``focal_contrast``)
    outside it at or above the generic seed level are also allowed.  Candidates
    hotter than the upper band limit are rejected.  The index lesion is the
    allowed candidate within the band ``read_band`` x read SUVmax whose SUVmax is
    closest (log ratio) to the read; further lesions (at or above the generic seed
    level) are added by TLG up to the read's lesion count, with no more lesions
    outside the treated region than the read's new-lesion count.  Without a
    candidate in the band (``matched`` false; the read's lesion lies outside the
    thoracic search region or was excluded) only candidates meeting the generic
    seed level inside the treated region are kept, up to the read's count.
    """
    lo, hi = params.read_band
    target = float(read.suvmax or 0.0)
    n_new = int(read.n_new_lesions or 0)
    live = [r for r in cands.records if not r["reasons"]]
    for r in cands.records:
        r["in_treated_region"] = treated is None or _peak_in(treated, r)
    for r in live:
        if r["suvmax"] > hi * target:
            r["reasons"].append("suvmax_above_read_band")
        elif not r["in_treated_region"]:
            if not (n_new > 0 and (r["contrast"] or 0.0) >= params.focal_contrast
                    and r["suvmax"] >= cands.rule_level):
                r["reasons"].append("outside_treated_region")
    live = [r for r in live if not r["reasons"]]
    in_band = [r for r in live if r["suvmax"] >= lo * target]
    info: dict[str, Any] = {"band": [lo, hi], "target_suvmax": _f(target),
                            "band_suvmax": [_f(lo * target), _f(hi * target)]}
    n_max = min(params.max_lesions, int(read.n_lesions)) if read.n_lesions else params.max_lesions
    if not in_band:
        # The read's index lesion is not among the thoracic candidates (e.g. it lies outside the search
        # region): keep generic-rule lesions inside the treated region, up to the read's count.
        kept_fb: list[dict[str, Any]] = []
        for r in sorted(live, key=lambda r: -(r["tlg"] or 0.0)):
            if not r["in_treated_region"] or treated is None or r["suvmax"] < cands.rule_level:
                r["reasons"].append("no_candidate_matches_read")
            elif len(kept_fb) >= n_max:
                r["reasons"].append("beyond_read_lesion_count")
            else:
                kept_fb.append(r)
        info.update(matched=False, fallback="generic_rule_in_treated_region", n_fallback=len(kept_fb))
        return [r["id"] for r in kept_fb], info
    index = min(in_band, key=lambda r: (abs(np.log(r["suvmax"] / target)), -(r["tlg"] or 0.0)))
    kept = [index]
    n_out = int(not index["in_treated_region"])
    for r in sorted((r for r in live if r is not index), key=lambda r: -(r["tlg"] or 0.0)):
        if r["suvmax"] < cands.rule_level:
            r["reasons"].append("secondary_below_seed_threshold")
        elif len(kept) >= n_max:
            r["reasons"].append("beyond_read_lesion_count")
        elif not r["in_treated_region"] and n_out >= n_new:
            r["reasons"].append("beyond_read_new_lesion_count")
        else:
            kept.append(r)
            n_out += int(not r["in_treated_region"])
    info.update(matched=True, index_candidate=index["id"], index_ratio=_f(index["suvmax"] / target),
                n_outside_treated=n_out)
    return [r["id"] for r in kept], info


def unguided_seed_level(rule_level: float, ref: Reference, params: SegmentationParams) -> float:
    """Seed level of the unguided rule: low enough for both of its acceptance criteria."""
    return float(max(min(rule_level, ref.threshold, params.unguided_abs_suvmax), ref.bloodpool_mean))


def select_post_unguided(cands: CandidateSet, treated: np.ndarray | None,
                         params: SegmentationParams) -> tuple[list[int], dict[str, Any]]:
    """Strict post-treatment rule without a central read.

    A candidate is kept when it is focal (``focal_contrast``) with SUVpeak at or
    above the PERCIST threshold (1.5 x liver mean + 2 SD) and its peak lies in the
    treated region, or when its SUVmax reaches ``unguided_abs_suvmax`` anywhere in
    the thoracic search region; at most ``max_lesions`` by TLG.
    """
    thr = cands.reference.threshold
    live = [r for r in cands.records if not r["reasons"]]
    kept = []
    for r in cands.records:
        r["in_treated_region"] = _peak_in(treated, r)
    for r in live:
        focal = (r["contrast"] or 0.0) >= params.focal_contrast
        if r["suvmax"] >= params.unguided_abs_suvmax:
            kept.append(r)
        elif r["in_treated_region"] and focal and r["suvpeak"] >= thr:
            kept.append(r)
        else:
            r["reasons"].append("unguided_rule_not_met")
    kept.sort(key=lambda r: -(r["tlg"] or 0.0))
    for r in kept[params.max_lesions:]:
        r["reasons"].append("beyond_max_lesions")
    return [r["id"] for r in kept[:params.max_lesions]], {"percist_threshold": _f(thr),
                                                           "absolute_suvmax": params.unguided_abs_suvmax}


# --------------------------------------------------------------------------- treated region
def align_lung_masks(fixed: np.ndarray, fixed_ref: sitk.Image, moving: np.ndarray, moving_ref: sitk.Image,
                     seed: int = 1) -> tuple[sitk.Transform, dict[str, Any]]:
    """Rigid transform mapping ``fixed`` physical points into ``moving`` from lung masks.

    The masks are smoothed (3 mm Gaussian) and registered by mean squares after
    centre-of-mass initialisation.  Lung Dice before (scanner coordinates) and
    after alignment is reported.
    """
    def img(a: np.ndarray, ref: sitk.Image) -> sitk.Image:
        i = sitk.GetImageFromArray(a.astype(np.float32))
        i.CopyInformation(ref)
        return sitk.SmoothingRecursiveGaussian(i, 3.0)

    f, mv = img(fixed, fixed_ref), img(moving, moving_ref)
    tx = sitk.CenteredTransformInitializer(f, mv, sitk.Euler3DTransform(),
                                           sitk.CenteredTransformInitializerFilter.MOMENTS)
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMeanSquares()
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.25, seed)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.01, numberOfIterations=200,
                                               relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([2, 1])
    r.SetSmoothingSigmasPerLevel([1.0, 0.0])
    r.SetInitialTransform(tx, inPlace=True)
    r.Execute(f, mv)
    mov_img = sitk.GetImageFromArray(moving.astype(np.uint8))
    mov_img.CopyInformation(moving_ref)

    def dice(t: sitk.Transform) -> float:
        warped = sitk.GetArrayFromImage(sitk.Resample(mov_img, fixed_ref, t, sitk.sitkNearestNeighbor, 0)) > 0
        return _dice(fixed, warped)

    eu = sitk.Euler3DTransform(tx)
    info = {"lung_dice_before": _f(dice(sitk.Transform())), "lung_dice_after": _f(dice(tx)),
            "translation_mm": [round(float(v), 1) for v in eu.GetTranslation()],
            "rotation_deg": [round(float(np.degrees(v)), 2) for v in (eu.GetAngleX(), eu.GetAngleY(), eu.GetAngleZ())]}
    return tx, info


def propagated_pretreatment_region(pre_mask_dir: Path, vol: VisitVolumes,
                                   organs: OrganSet) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Pre-treatment lesion union mapped onto the post-treatment grid by rigid lung-mask alignment."""
    seg = _read_json(pre_mask_dir / SEGMENTATION_JSON)
    if not seg or seg.get("status") != "ok":
        return None, {"available": False, "reason": "no_pretreatment_segmentation"}
    if not seg.get("n_lesions"):
        return None, {"available": False, "reason": "no_pretreatment_lesion"}
    files = {k: pre_mask_dir / f"{k}.nii.gz" for k in ("lesion_union", "lung_left", "lung_right")}
    if not all(p.exists() for p in files.values()):
        return None, {"available": False, "reason": "pretreatment_masks_missing"}
    imgs = {k: to_processing_grid(sitk.ReadImage(str(p), sitk.sitkUInt8)) for k, p in files.items()}
    pre_ref = imgs["lesion_union"]
    pre_lungs = (sitk.GetArrayFromImage(imgs["lung_left"]) > 0) | (sitk.GetArrayFromImage(imgs["lung_right"]) > 0)
    post_lungs = organs.masks["lung_left"] | organs.masks["lung_right"]
    vox_pre = float(np.prod(pre_ref.GetSpacing())) / 1000.0
    if pre_lungs.sum() * vox_pre < 300.0 or post_lungs.sum() * vol.voxel_ml < 300.0:
        return None, {"available": False, "reason": "lungs_unavailable"}
    tx, info = align_lung_masks(post_lungs, vol.ref, pre_lungs, pre_ref)
    region = sitk.GetArrayFromImage(sitk.Resample(imgs["lesion_union"], vol.ref, tx, sitk.sitkNearestNeighbor, 0,
                                                  sitk.sitkUInt8)) > 0
    info.update(available=True, pretreatment_created=seg.get("created"),
                pretreatment_n_lesions=seg.get("n_lesions"),
                pretreatment_mtv_ml=(seg.get("patient_level") or {}).get("mtv_ml"),
                propagated_ml=_f(float(region.sum() * vol.voxel_ml)))
    if not region.any():
        return None, {**info, "available": False, "reason": "propagated_region_outside_field_of_view"}
    return region, info


# --------------------------------------------------------------------------- lesion stage
@dataclass
class LesionResult:
    labels: np.ndarray                      # uint16 instance labels of accepted lesions (1..N by TLG)
    lesions: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    rejected_counts: dict[str, int]
    reference: Reference
    search_ml: float
    seed_level: float
    rule: str
    read_guided: bool
    rule_details: dict[str, Any]
    n_candidates: int
    flags: list[str]


def _side(offset_mm: float, tol: float) -> str:
    if offset_mm > tol:
        return "left"
    if offset_mm < -tol:
        return "right"
    return "midline"


LESION_RULES = ("pre_unguided", "post_read_negative", "post_read_guided", "post_unguided")
_RECORD_DROP = ("peak_voxel_zyx", "midline_offset_mm", "id")


def segment_lesions(vol: VisitVolumes, organs: OrganSet, visit: str,
                    params: SegmentationParams = DEFAULT_PARAMS, read: CentralRead | None = None,
                    treated: np.ndarray | None = None) -> LesionResult:
    """Lesion stage of one visit.

    * ``pre``: candidates of :func:`generate_candidates` without exclusion
      reasons, at most ``max_lesions`` ranked by TLG (``pre_unguided``).
    * ``post`` with a central read reporting no residual lesion: empty mask, an
      observed zero (``post_read_negative``); candidates are still recorded.
    * ``post`` with a read reporting residual disease:
      :func:`select_post_guided` (``post_read_guided``).
    * ``post`` without a read: :func:`select_post_unguided` (``post_unguided``,
      flag ``post_rule_unguided``).

    ``treated`` is the dilated pre-treatment lesion region on this grid (post only).
    Accepted lesions are labelled 1..N in order of decreasing TLG.
    """
    flags: list[str] = []
    ref = compute_reference(vol.suv, organs, vol.spacing, params)
    details: dict[str, Any] = {}
    read_guided = False
    if visit == "pre":
        rule = "pre_unguided"
        cands = generate_candidates(vol, organs, params, reference=ref)
        keep, details = select_pre(cands, params)
    elif read is not None and read.negative:
        rule, read_guided = "post_read_negative", True
        cands = generate_candidates(vol, organs, params, reference=ref)
        for r in cands.records:
            r["in_treated_region"] = _peak_in(treated, r)
            if not r["reasons"]:
                r["reasons"].append("central_read_no_residual")
        keep = []
    elif read is not None:
        rule, read_guided = "post_read_guided", True
        level = guided_seed_level(rule_seed_level(ref, params), read, ref, params)
        cands = generate_candidates(vol, organs, params, seed_level=level, reference=ref,
                                    min_contrast=min(params.min_contrast, params.focal_contrast))
        keep, details = select_post_guided(cands, read, treated, params)
        if not details.get("matched"):
            flags.append("read_positive_unmatched")
    else:
        rule = "post_unguided"
        flags.append("post_rule_unguided")
        cands = generate_candidates(vol, organs, params, reference=ref,
                                    seed_level=unguided_seed_level(rule_seed_level(ref, params), ref, params))
        keep, details = select_post_unguided(cands, treated, params)
    if visit == "post" and treated is None:
        flags.append("treated_region_unavailable")
    if not heart_pet_plausible(organs, params):
        flags.append("heart_pet_shift_implausible")
    if ref.clamped:
        flags.append("reference_threshold_clamped")
    if ref.kind != "liver":
        flags.append(f"reference_{ref.kind}")

    by_id = {r["id"]: r for r in cands.records}
    kept = sorted((by_id[i] for i in keep), key=lambda r: -(r["tlg"] or 0.0))
    labels = np.zeros(vol.suv.shape, dtype=np.uint16)
    lut = np.zeros(int(cands.labels.max()) + 1, dtype=np.uint16)
    lesions = []
    for new_id, r in enumerate(kept, start=1):
        lut[r["id"]] = new_id
        lesions.append({"label": new_id, "candidate": r["id"],
                        **{k: v for k, v in r.items() if k not in _RECORD_DROP and k != "reasons"}})
    if kept:
        labels = lut[cands.labels]
    rejected = [{"candidate": r["id"], **{k: v for k, v in r.items() if k not in _RECORD_DROP}}
                for r in cands.records if r["id"] not in set(keep)]
    if any(les["touches_fov_edge"] for les in lesions):
        flags.append("lesion_touches_fov_edge")
    if any(les.get("overlap", {}).get("heart", 0.0) > 0.2 for les in lesions):
        flags.append("lesion_near_heart")
    counts: Counter[str] = Counter()
    for rec in rejected:
        for reason in rec["reasons"]:
            counts[reason] += 1
    rejected.sort(key=lambda d: -(d["suvmax"] or 0.0))
    details.update(seed_level=_f(cands.seed_level), rule_seed_level=_f(cands.rule_level),
                   n_seeds=cands.n_seeds)
    return LesionResult(labels=labels, lesions=lesions, rejected=rejected[:200], rejected_counts=dict(counts),
                        reference=ref, search_ml=float(cands.search.sum() * vol.voxel_ml),
                        seed_level=cands.seed_level, rule=rule, read_guided=read_guided, rule_details=details,
                        n_candidates=len(cands.records), flags=flags)


# --------------------------------------------------------------------------- per-visit pipeline
def organ_qc_flags(organs: OrganSet, vox_ml: float) -> tuple[dict[str, float], list[str]]:
    vols = {k: round(float(v.sum() * vox_ml), 1) for k, v in organs.masks.items()}
    flags: list[str] = []
    lung_total = vols["lung_left"] + vols["lung_right"]
    if vols["lung_left"] < 100 or vols["lung_right"] < 100:
        flags.append("lung_side_missing")
    if not (1500.0 <= lung_total <= 9000.0):
        flags.append("lung_volume_implausible")
    if not (250.0 <= vols["heart"] <= 1500.0):
        flags.append("heart_volume_implausible")
    if vols["mediastinum"] < 50.0:
        flags.append("mediastinum_small")
    return vols, flags


def _digest(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=_json_default).encode()).hexdigest()[:12]


def _pretreatment_stamp(pre_mask_dir: str | None) -> dict[str, Any] | None:
    """Identity of the pre-treatment segmentation a post-treatment visit depends on."""
    if not pre_mask_dir:
        return None
    seg = _read_json(Path(pre_mask_dir) / SEGMENTATION_JSON)
    if not seg:
        return None
    return {"status": seg.get("status"), "created": seg.get("created"), "fingerprint": _digest(seg.get("fingerprint"))}


def _visit_fingerprint(meta: dict[str, Any], has_ct: bool, ts_meta: dict[str, Any] | None,
                       params: SegmentationParams, atlases: Sequence[Atlas] = (), *, visit: str = "pre",
                       form: dict[str, Any] | None = None, partition: str | None = None,
                       pre_mask_dir: str | None = None) -> dict[str, Any]:
    fp = {**input_fingerprint(meta, has_ct),
          "atlases": [f"{a.patient_id}/{a.visit}" for a in atlases],
          "totalseg": None if not ts_meta else {"status": ts_meta.get("status"), "created": ts_meta.get("created"),
                                                "mode": ts_meta.get("mode")},
          "segmentation_version": SEGMENTATION_VERSION, "params": params.digest(), "partition": partition}
    if visit == "post":
        fp["form"] = form or None
        fp["pretreatment"] = _pretreatment_stamp(pre_mask_dir)
    return fp


def segmentation_is_current(mask_dir: Path, fingerprint: dict[str, Any]) -> bool:
    seg = _read_json(mask_dir / SEGMENTATION_JSON)
    if not seg or seg.get("fingerprint") != fingerprint:
        return False
    names = [f"{n}.nii.gz" for n in ORGAN_FILES] + ["heart_pet.nii.gz", "lesions.nii.gz", "lesion_union.nii.gz"]
    return seg.get("status") != "ok" or all((mask_dir / n).exists() for n in names)


def _write_image(img: sitk.Image, path: Path) -> None:
    tmp = path.with_name("tmp_" + path.name)
    sitk.WriteImage(img, str(tmp), useCompression=True)
    os.replace(tmp, path)


def derive_organs(vol: VisitVolumes, md: Path, ts_ok: bool, ts_meta: dict[str, Any] | None,
                  atlases: Sequence[Atlas]) -> tuple[OrganSet, list[str]]:
    """Organ masks of a visit: CT labels, else atlas transfer, else CT thresholds."""
    flags: list[str] = []
    organs: OrganSet | None = None
    if ts_ok:
        organs = organs_from_labels(labels_on_grid(md / TOTALSEG_FILE, vol.ref), vol, "totalsegmentator")
    else:
        if ts_meta and ts_meta.get("status") == "failed":
            flags.append("totalseg_failed")
        if atlases:
            try:
                organs = organs_from_atlases(vol, atlases)
            except RuntimeError as exc:
                flags.append(f"atlas_failed:{exc}")
        if organs is None and vol.ct is not None:
            organs = organs_from_ct_threshold(vol)
    if organs is None:
        raise RuntimeError("no organ masks could be derived (no CT labels, atlas or CT)")
    return organs, flags


TREATED_REGION_FILE = "treated_region.nii.gz"


def process_visit(patient_id: str, visit: str, nifti_dir: str, mask_dir: str,
                  atlases: Sequence[Atlas] = (), params: SegmentationParams = DEFAULT_PARAMS,
                  force: bool = False, *, partition: str | None = None, form: dict[str, Any] | None = None,
                  pre_mask_dir: str | None = None) -> dict[str, Any]:
    """Organ masks and lesion segmentation for one visit; returns the visit summary.

    ``form`` holds the raw lesion-evaluation form values of the visit (keys of
    :data:`FORM_COLUMNS`); it guides only post-treatment visits.  ``pre_mask_dir``
    is the patient's pre-treatment mask folder (post-treatment visits only).
    """
    nd, md = Path(nifti_dir), Path(mask_dir)
    meta = _read_json(nd / "meta.json") or {}
    has_ct = (nd / "ct.nii.gz").exists() and (nd / "ct_on_pet.nii.gz").exists()
    ts_meta = _read_json(md / TOTALSEG_META)
    if ts_meta and ts_meta.get("inputs") != input_fingerprint(meta, has_ct):
        ts_meta = None
    ts_ok = bool(ts_meta and ts_meta.get("status") == "ok" and (md / TOTALSEG_FILE).exists())
    if ts_ok:
        atlases = ()
    if visit != "post":
        pre_mask_dir = None
    fp = _visit_fingerprint(meta, has_ct, ts_meta, params, atlases, visit=visit, form=form, partition=partition,
                            pre_mask_dir=pre_mask_dir)
    if not force and segmentation_is_current(md, fp):
        seg = _read_json(md / SEGMENTATION_JSON) or {}
        return {"patient_id": patient_id, "visit": visit, "status": seg.get("status"), "skipped": True}
    md.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out: dict[str, Any] = {"patient_id": patient_id, "visit": visit, "case_number": case_from_patient_id(patient_id),
                           "partition": partition, "fingerprint": fp, "segmentation_version": SEGMENTATION_VERSION,
                           "lmdsurv_version": __version__, "params": asdict(params),
                           "tuned_parameters": params.tuned(), "tuning_record": f"derived/{TUNING_FILE}",
                           "created": time.time()}
    try:
        vol = load_visit(nd, use_ct=has_ct)
        flags: list[str] = [f"convert:{f}" for f in meta.get("qc_flags", [])]
        if not has_ct:
            flags.append("no_ct")
        organs, oflags = derive_organs(vol, md, ts_ok, ts_meta, atlases)
        flags += oflags
        vols, qflags = organ_qc_flags(organs, vol.voxel_ml)
        flags += organs.flags + qflags
        read = CentralRead.from_form(visit, form, (meta.get("suv") or {}).get("mode")) if visit == "post" else None
        treated = None
        treated_info: dict[str, Any] | None = None
        if visit == "post":
            if pre_mask_dir:
                region, treated_info = propagated_pretreatment_region(Path(pre_mask_dir), vol, organs)
            else:
                region, treated_info = None, {"available": False, "reason": "no_pretreatment_visit"}
            if region is not None:
                treated = dilate_mm(region, params.treated_margin_mm, vol.spacing)
                treated_info.update(margin_mm=params.treated_margin_mm,
                                    region_ml=_f(float(treated.sum() * vol.voxel_ml)))
                if (treated_info.get("lung_dice_after") or 0.0) < params.lung_alignment_min_dice:
                    flags.append("treated_region_alignment_poor")
        res = segment_lesions(vol, organs, visit, params, read=read, treated=treated)
        flags += res.flags
        search = thoracic_search_region(organs, vol.spacing)
        if vol.ct_coverage is not None:
            cov_frac = float(vol.ct_coverage[search].mean()) if search.any() else 0.0
            out["ct_thorax_coverage"] = round(cov_frac, 3)
            if cov_frac < 0.9:
                flags.append("ct_partial_thorax_coverage")
        union = res.labels > 0
        for name in ORGAN_FILES:
            _write_image(vol.to_output(organs.masks[name], np.uint8), md / f"{name}.nii.gz")
        _write_image(vol.to_output(organs.aux.get("heart_pet", organs.masks["heart"]), np.uint8),
                     md / "heart_pet.nii.gz")
        _write_image(vol.to_output(res.labels, np.uint16), md / "lesions.nii.gz")
        _write_image(vol.to_output(union, np.uint8), md / "lesion_union.nii.gz")
        if treated is not None:
            _write_image(vol.to_output(treated, np.uint8), md / TREATED_REGION_FILE)
        else:
            (md / TREATED_REGION_FILE).unlink(missing_ok=True)
        les = res.lesions
        primary = max(les, key=lambda d: d["tlg"] or 0.0) if les else None
        vox_ml = vol.voxel_ml
        out.update({
            "status": "ok",
            "has_ct": has_ct,
            "organ_source": organs.source,
            "organ_details": organs.details,
            "organ_volumes_ml": vols,
            "reference": asdict(res.reference),
            "search_region_ml": round(res.search_ml, 1),
            "lesion_rule": res.rule,
            "read_guided": res.read_guided,
            "central_read": read.to_dict() if read is not None else None,
            "rule_details": res.rule_details,
            "treated_region": treated_info,
            "n_candidates": res.n_candidates,
            "n_lesions": len(les),
            "observed_zero": len(les) == 0,
            "patient_level": {
                "suvmax": max((d["suvmax"] for d in les), default=0.0),
                "suvpeak": max((d["suvpeak"] for d in les), default=0.0),
                "suvmean": _f(float(vol.suv[union].mean())) if union.any() else 0.0,
                "mtv_ml": _f(float(union.sum() * vox_ml)) if union.any() else 0.0,
                "tlg": _f(float(vol.suv[union].sum() * vox_ml)) if union.any() else 0.0,
                "primary_label": primary["label"] if primary else None,
                "primary_side": primary["laterality"] if primary else None,
                "primary_compartment": primary["compartment"] if primary else None,
            },
            "lesions": les,
            "rejected_counts": res.rejected_counts,
            "rejected": res.rejected,
            "qc_flags": sorted(set(flags)),
            "seconds": round(time.time() - t0, 1),
        })
    except Exception as exc:
        log.exception("segmentation of %s %s failed", patient_id, visit)
        out.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc(limit=6), seconds=round(time.time() - t0, 1))
    _write_json(md / SEGMENTATION_JSON, out)
    return {"patient_id": patient_id, "visit": visit, "status": out["status"], "skipped": False,
            "n_lesions": out.get("n_lesions"), "organ_source": out.get("organ_source"), "error": out.get("error"),
            "lesion_rule": out.get("lesion_rule")}


def _process_worker(job: dict[str, Any]) -> dict[str, Any]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    try:
        return process_visit(**job)
    except Exception as exc:  # defensive: never let one visit stop the pool
        return {"patient_id": job.get("patient_id"), "visit": job.get("visit"), "status": "failed",
                "skipped": False, "error": f"{type(exc).__name__}: {exc}"}


def remove_stale_masks(paths: Paths) -> int:
    """Remove mask folders whose converted visit no longer exists."""
    n = 0
    for d in sorted(paths.masks.glob("*/*")):
        if d.is_dir() and not (paths.nifti / d.parent.name / d.name / "meta.json").exists():
            shutil.rmtree(d)
            n += 1
    return n


RECONVERTED_FILE = "reconverted_visits.json"


def reconverted_visits(paths: Paths) -> tuple[set[tuple[str, str]], float | None]:
    """Visits listed as re-converted after an SUV correction and the time of that listing."""
    rec = _read_json(paths.derived / RECONVERTED_FILE) or {}
    visits = {(str(v.get("patient_id")), str(v.get("visit"))) for v in rec.get("visits") or []
              if isinstance(v, dict)}
    created = rec.get("created")
    stamp: float | None = None
    if isinstance(created, (int, float)):
        stamp = float(created)
    elif isinstance(created, str):
        try:
            stamp = time.mktime(time.strptime(created[:19], "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            stamp = None
    if stamp is None and visits:
        stamp = (paths.derived / RECONVERTED_FILE).stat().st_mtime
    return visits, stamp


WORKER_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                      "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")


def limit_worker_threads(n: int = 2) -> None:
    """Cap native thread pools of worker processes started after this call (many workers per host)."""
    for var in WORKER_THREAD_VARS:
        os.environ.setdefault(var, str(n))


def _run_jobs(jobs: list[dict[str, Any]], workers: int, status: StatusWriter, counts: Counter[str]) -> None:
    if not jobs:
        return
    limit_worker_threads()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))),
                             mp_context=worker_context()) as ex:
        futs = [ex.submit(_process_worker, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            key = "skipped" if r.get("skipped") else str(r.get("status"))
            counts[key] += 1
            if r.get("status") == "failed":
                log.warning("%s %s failed: %s", r["patient_id"], r["visit"], r.get("error"))
            status.step(message=f"{r['patient_id']} {r['visit']} {key}", **{f"n_{k}": c for k, c in counts.items()})


def run_segmentation(paths: Paths, *, workers: int = 2, force: bool = False,
                     patients: Sequence[str] | None = None, params: SegmentationParams = DEFAULT_PARAMS,
                     totalseg_mode: str = "fast", status: StatusWriter | None = None,
                     wait_for_labels: bool | None = None) -> dict[str, Any]:
    """CPU stage over all converted visits (skips visits whose outputs are current).

    Pre-treatment visits are processed first; post-treatment visits follow
    because their treated region is propagated from the pre-treatment lesions
    (a changed pre-treatment segmentation invalidates the post-treatment one).
    Visits listed in ``derived/reconverted_visits.json`` whose segmentation
    predates that listing are recomputed.  Visits with a CT whose
    TotalSegmentator labelling has not been attempted yet are left for a later
    pass when ``wait_for_labels`` (default: whenever TotalSegmentator is
    installed).
    """
    if wait_for_labels is None:
        wait_for_labels = totalseg_available()
    removed = remove_stale_masks(paths)
    visits = converted_visits(paths, patients)
    pool = atlas_pool(paths)
    forms, partitions = load_form_reads(paths)
    redo, redo_stamp = reconverted_visits(paths)
    jobs: dict[str, list[dict[str, Any]]] = {"pre": [], "post": []}
    n_redo = 0
    for v in visits:
        pid, visit = v["patient_id"], v["visit"]
        md = visit_mask_dir(paths, pid, visit)
        ts_meta = _read_json(md / TOTALSEG_META)
        fp_in = input_fingerprint(v["meta"], v["has_ct"])
        ts_ok = bool(ts_meta and ts_meta.get("status") == "ok" and ts_meta.get("inputs") == fp_in)
        if v["has_ct"] and wait_for_labels and not totalseg_is_current(md, fp_in, totalseg_mode):
            continue          # labelling still pending for this CT
        atl: list[Atlas] = []
        if not ts_ok:
            geom = (v["meta"].get("pet") or {}).get("geometry") or {}
            try:
                zext = float(geom["size"][2]) * float(geom["spacing"][2])
            except (KeyError, IndexError, TypeError):
                zext = float("nan")
            atl = choose_atlases(pool, pid, visit, zext)
        job_force = force
        if (pid, visit) in redo and redo_stamp is not None:
            seg = _read_json(md / SEGMENTATION_JSON) or {}
            if float(seg.get("created") or 0.0) < redo_stamp:
                job_force = True
                n_redo += 1
        pre_md = visit_mask_dir(paths, pid, "pre")
        jobs.setdefault(visit, []).append({
            "patient_id": pid, "visit": visit, "nifti_dir": v["nifti_dir"], "mask_dir": str(md), "atlases": atl,
            "params": params, "force": job_force, "partition": partitions.get(pid), "form": forms.get((pid, visit)),
            "pre_mask_dir": str(pre_md) if visit == "post" and (paths.nifti / pid / "pre" / "meta.json").exists()
            else None})
    n_jobs = sum(len(j) for j in jobs.values())
    status = status or StatusWriter("segment", directory=paths.status)
    status.set(total=n_jobs, done=0, state="running", message=f"lesion segmentation: {n_jobs} visits",
               extra={"phase": "segment", "visits_converted": len(visits), "stale_removed": removed,
                      "reconverted_redone": n_redo, "params": params.digest()})
    counts: Counter[str] = Counter()
    for visit in ("pre", "post"):
        _run_jobs(jobs.get(visit, []), workers, status, counts)
    for visit, js in jobs.items():
        if visit not in ("pre", "post"):
            _run_jobs(js, workers, status, counts)
    return {"visits_converted": len(visits), "jobs": n_jobs, "counts": dict(counts),
            "visits_waiting_for_labels": len(visits) - n_jobs, "stale_removed": removed,
            "reconverted_redone": n_redo}


# --------------------------------------------------------------------------- summaries
def build_index(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Visit-level and lesion-level tables from every ``segmentation.json``."""
    rows, lrows = [], []
    for p in sorted(paths.masks.glob(f"*/*/{SEGMENTATION_JSON}")):
        s = _read_json(p)
        if not s:
            continue
        pl = s.get("patient_level") or {}
        ref = s.get("reference") or {}
        vols = s.get("organ_volumes_ml") or {}
        read = s.get("central_read") or {}
        tr = s.get("treated_region") or {}
        meta = _read_json(paths.nifti / str(s.get("patient_id")) / str(s.get("visit")) / "meta.json") or {}
        rows.append({
            "patient_id": s.get("patient_id"), "visit": s.get("visit"), "case_number": s.get("case_number"),
            "partition": s.get("partition"), "status": s.get("status"), "error": s.get("error"),
            "has_ct": s.get("has_ct"), "organ_source": s.get("organ_source"),
            "suv_mode": (meta.get("suv") or {}).get("mode"),
            "lesion_rule": s.get("lesion_rule"), "read_guided": s.get("read_guided"),
            "read_matched": (s.get("rule_details") or {}).get("matched"),
            "n_candidates": s.get("n_candidates"), "n_lesions": s.get("n_lesions"),
            "observed_zero": s.get("observed_zero"),
            "suvmax": pl.get("suvmax"), "suvpeak": pl.get("suvpeak"), "suvmean": pl.get("suvmean"),
            "mtv_ml": pl.get("mtv_ml"), "tlg": pl.get("tlg"), "primary_side": pl.get("primary_side"),
            "primary_compartment": pl.get("primary_compartment"),
            "read_suvmax": read.get("suvmax"), "read_suvpeak": read.get("suvpeak"),
            "read_n_lesions": read.get("n_lesions"), "read_n_new_lesions": read.get("n_new_lesions"),
            "read_mtv_ml": read.get("mtv_ml"), "read_suv_scale": read.get("suv_scale"),
            "seed_level": (s.get("rule_details") or {}).get("seed_level"),
            "treated_region_available": tr.get("available"), "treated_region_ml": tr.get("region_ml"),
            "treated_lung_dice": tr.get("lung_dice_after"),
            "reference_kind": ref.get("kind"), "reference_mean": ref.get("mean"), "reference_sd": ref.get("sd"),
            "reference_threshold": ref.get("threshold"), "bloodpool_mean": ref.get("bloodpool_mean"),
            "bloodpool_sd": ref.get("bloodpool_sd"),
            # Blood pool above the liver reference is not physiological (contaminated aortic estimate).
            "bloodpool_exceeds_liver": bool(ref.get("kind") == "liver" and (ref.get("bloodpool_mean") or 0.0)
                                            > (ref.get("mean") or np.inf)),
            **{f"vol_{k}_ml": vols.get(k) for k in ORGAN_FILES},
            "search_region_ml": s.get("search_region_ml"),
            "ct_thorax_coverage": s.get("ct_thorax_coverage"),
            "n_rejected": int(sum((s.get("rejected_counts") or {}).values())),
            "qc_flags": ";".join(s.get("qc_flags") or []), "path": str(p.parent),
        })
        for les in s.get("lesions") or []:
            lrows.append({"patient_id": s.get("patient_id"), "visit": s.get("visit"),
                          "partition": s.get("partition"), "lesion_rule": s.get("lesion_rule"),
                          **{k: v for k, v in les.items() if k not in ("overlap", "centroid_voxel_zyx",
                                                                        "centroid_mm_xyz")},
                          "centroid_x_mm": les["centroid_mm_xyz"][0], "centroid_y_mm": les["centroid_mm_xyz"][1],
                          "centroid_z_mm": les["centroid_mm_xyz"][2]})
    index = pd.DataFrame(rows)
    lesions = pd.DataFrame(lrows)
    paths.derived.mkdir(parents=True, exist_ok=True)
    _write_parquet(index, paths.derived / "segmentation_index.parquet")
    _write_parquet(lesions, paths.derived / "segmentation_lesions.parquet")
    return index, lesions


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name("tmp_" + path.name)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def form_table(paths: Paths, index: pd.DataFrame) -> pd.DataFrame:
    """Central-read values per visit with SUVs rescaled to the image scale (see ``FORM_SUV_SCALE_BY_MODE``)."""
    forms, _ = load_form_reads(paths)
    mode = {(r.patient_id, r.visit): r.suv_mode for r in index.itertuples()} if "suv_mode" in index else {}
    rows = []
    for (pid, visit), raw in forms.items():
        read = CentralRead.from_form(visit, raw, mode.get((pid, visit)))
        if read is None:
            continue
        rows.append({"patient_id": pid, "visit": visit, "form_suvmax": read.suvmax, "form_suvpeak": read.suvpeak,
                     "form_suvmax_raw": read.form_suvmax, "form_n_lesions": read.n_lesions,
                     "form_mtv": read.mtv_ml, "form_suv_scale": read.suv_scale, "form_negative": read.negative})
    return pd.DataFrame(rows, columns=["patient_id", "visit", "form_suvmax", "form_suvpeak", "form_suvmax_raw",
                                       "form_n_lesions", "form_mtv", "form_suv_scale", "form_negative"])


def _agreement(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    from scipy import stats

    ok = a.notna() & b.notna()
    a, b = a[ok].astype(float), b[ok].astype(float)
    out: dict[str, Any] = {"n": int(len(a))}
    if len(a) == 0:
        return out
    d = a - b
    out.update(median_auto=_f(float(a.median())), median_form=_f(float(b.median())),
               median_abs_diff=_f(float(np.median(np.abs(d)))), median_diff_auto_minus_form=_f(float(np.median(d))),
               iqr_diff=[_f(float(np.percentile(d, 25))), _f(float(np.percentile(d, 75)))])
    if len(a) >= 3 and a.nunique() >= 2 and b.nunique() >= 2:
        rho, p = stats.spearmanr(a, b)
        out.update(spearman_rho=_f(rho), spearman_p=float(p))
    return out


def zero_positive_table(auto_zero: pd.Series, form_zero: pd.Series) -> dict[str, Any]:
    """2 x 2 table of zero versus positive lesion burden with raw agreement and Cohen's kappa."""
    tab = {"both_zero": int((auto_zero & form_zero).sum()), "auto_zero_form_pos": int((auto_zero & ~form_zero).sum()),
           "auto_pos_form_zero": int((~auto_zero & form_zero).sum()), "both_pos": int((~auto_zero & ~form_zero).sum())}
    n = sum(tab.values())
    if not n:
        return {**tab, "n": 0}
    po = (tab["both_zero"] + tab["both_pos"]) / n
    pa = ((tab["both_zero"] + tab["auto_zero_form_pos"]) * (tab["both_zero"] + tab["auto_pos_form_zero"])
          + (tab["both_pos"] + tab["auto_pos_form_zero"]) * (tab["both_pos"] + tab["auto_zero_form_pos"])) / n ** 2
    return {**tab, "n": n, "agreement": _f(po), "cohen_kappa": _f((po - pa) / (1 - pa)) if pa < 1 else None}


def _agreement_block(g: pd.DataFrame) -> dict[str, Any]:
    pos = g["form_n_lesions"].fillna(1).gt(0) & g["form_suvmax"].fillna(0).gt(0)
    both_pos = pos & (g["n_lesions"] > 0)
    auto_zero = g["n_lesions"] == 0
    block: dict[str, Any] = {
        "n": int(len(g)),
        "suvmax": _agreement(g["suvmax"], g["form_suvmax"]),
        "suvpeak": _agreement(g["suvpeak"], g["form_suvpeak"]),
        "mtv": _agreement(g["mtv_ml"], g["form_mtv"]),
        "n_lesions": {**_agreement(g["n_lesions"], g["form_n_lesions"]),
                      "exact": _f(float((g["n_lesions"] == g["form_n_lesions"]).mean()))},
        "suvmax_where_both_positive": _agreement(g.loc[both_pos, "suvmax"], g.loc[both_pos, "form_suvmax"]),
        "mtv_where_both_positive": _agreement(g.loc[both_pos, "mtv_ml"], g.loc[both_pos, "form_mtv"]),
        "zero_vs_positive": zero_positive_table(auto_zero, ~pos),
        "auto_zero_fraction": _f(float(auto_zero.mean())),
        "form_zero_fraction": _f(float((~pos).mean())),
        "n_form_suv_rescaled": int((g["form_suv_scale"] != 1.0).sum()),
    }
    return block


def response_classes(paths: Paths, index: pd.DataFrame, forms: pd.DataFrame) -> dict[str, Any]:
    """Descriptive metabolic-response classes of landmark-eligible patients (automated and central read).

    Classes follow :func:`lmdsurv.features.biomarkers.response_label` (maximum
    SUVpeak and lesion count).  Only the eligibility flag of the cohort table is read.
    """
    from ..features.biomarkers import response_label

    cpath = paths.derived / "cohort.parquet"
    if not cpath.exists():
        return {}
    cohort = pd.read_parquet(cpath, columns=["patient_id", "landmark_eligible", "partition"])
    elig = cohort[cohort["landmark_eligible"].astype(bool)]
    ok = index[index["status"] == "ok"].set_index(["patient_id", "visit"])
    out: dict[str, Any] = {"n_landmark_eligible": int(len(elig))}

    def frame(src: pd.DataFrame, visit: str, peak: str, count: str) -> pd.DataFrame:
        d = src.xs(visit, level="visit")[[peak, count]].rename(columns={peak: "suvpeak_max", count: "lesion_count"})
        return d.astype(float)

    auto = response_label(frame(ok, "pre", "suvpeak", "n_lesions"), frame(ok, "post", "suvpeak", "n_lesions"))
    f = forms.set_index(["patient_id", "visit"])
    f = f[~f.index.duplicated()]
    form = response_label(frame(f, "pre", "form_suvpeak", "form_n_lesions").fillna(0.0),
                          frame(f, "post", "form_suvpeak", "form_n_lesions").fillna(0.0))
    for part, g in [("all", elig)] + list(elig.groupby("partition")):
        ids = pd.Index(g["patient_id"])
        a = auto.reindex(ids).dropna()
        fr = form.reindex(ids).dropna()
        both = a.index.intersection(fr.index)
        out[str(part)] = {
            "n_patients": int(len(ids)), "n_classified": int(len(a)),
            "automated": {str(k): int(v) for k, v in a.value_counts().items()},
            "central_read": {str(k): int(v) for k, v in fr.value_counts().items()},
            "agreement_with_read": _f(float((a[both] == fr[both]).mean())) if len(both) else None,
            "n_compared": int(len(both)),
        }
    return out


def form_agreement(paths: Paths, index: pd.DataFrame | None = None) -> dict[str, Any]:
    """Agreement of automated per-visit lesion measures with the central lesion-evaluation read.

    Reported separately for the development (sample) and honest-broker
    partitions and per lesion rule.  Post-treatment visits whose read reports no
    residual lesion are empty by construction (rule ``post_read_negative``), so
    the post-treatment zero-versus-positive table measures the read-positive
    visits for which no consistent candidate was found and the unguided visits.
    """
    if index is None:
        index = pd.read_parquet(paths.derived / "segmentation_index.parquet")
    res: dict[str, Any] = {"created": time.time(),
                           "form_suv_scale_by_mode": FORM_SUV_SCALE_BY_MODE,
                           "note": ("pre-treatment segmentation is not guided by the read; post-treatment "
                                    "segmentation is guided by the read where one exists (zero-versus-positive "
                                    "concordance of guided visits is partly by construction)")}
    if index.empty:
        res["n_matched"] = 0
        return res
    forms = form_table(paths, index)
    seg = index[index["status"] == "ok"]
    m = seg.merge(forms, on=["patient_id", "visit"], how="inner")
    res["n_matched"] = int(len(m))
    parts: dict[str, Any] = {}
    for part, gp in [("all", m)] + list(m.groupby("partition")):
        parts[str(part)] = {str(v): _agreement_block(g) for v, g in gp.groupby("visit")}
        post = gp[gp["visit"] == "post"]
        if not post.empty:
            parts[str(part)]["post_by_rule"] = {str(r): _agreement_block(g) for r, g in post.groupby("lesion_rule")}
    res["partitions"] = parts
    zero = {}
    for part, g in [("all", seg)] + list(seg.groupby("partition")):
        post = g[g["visit"] == "post"]
        zero[str(part)] = {"n_post_visits": int(len(post)),
                           "zero_residual_fraction": _f(float((post["n_lesions"] == 0).mean())) if len(post) else None,
                           "by_rule": {str(k): int(v) for k, v in post["lesion_rule"].value_counts().items()},
                           "read_positive_unmatched": int((post["lesion_rule"].eq("post_read_guided")
                                                           & post["read_matched"].eq(False)).sum())}
    res["post_zero_residual"] = zero
    res["response_classes"] = response_classes(paths, index, forms)
    _write_json(paths.derived / "segmentation_form_agreement.json", res)
    return res


def summarise(index: pd.DataFrame) -> dict[str, Any]:
    """Counts reported in the status file and on the command line."""
    if index.empty:
        return {"visits": 0}
    ok = index[index["status"] == "ok"]
    out: dict[str, Any] = {
        "visits": int(len(index)), "ok": int(len(ok)), "failed": int((index["status"] != "ok").sum()),
        "patients": int(ok["patient_id"].nunique()),
        "organ_source": {str(k): int(v) for k, v in ok["organ_source"].value_counts().items()},
        "reference_kind": {str(k): int(v) for k, v in ok["reference_kind"].value_counts().items()},
    }
    if "lesion_rule" in ok:
        out["lesion_rule"] = {str(k): int(v) for k, v in ok["lesion_rule"].value_counts().items()}
    if "bloodpool_exceeds_liver" in ok:
        out["bloodpool_exceeds_liver"] = int(ok["bloodpool_exceeds_liver"].sum())
    for visit, g in ok.groupby("visit"):
        out[str(visit)] = {
            "visits": int(len(g)),
            "zero_lesion_fraction": _f(float((g["n_lesions"] == 0).mean())),
            "median_n_lesions": _f(float(g["n_lesions"].median())),
            "median_suvmax": _f(float(g["suvmax"].median())),
            "median_mtv_ml": _f(float(g["mtv_ml"].median())),
            "max_mtv_ml": _f(float(g["mtv_ml"].max())),
        }
    flags = Counter(f for s in ok["qc_flags"].fillna("") for f in s.split(";") if f)
    out["qc_flags"] = dict(flags.most_common(25))
    return out


# --------------------------------------------------------------------------- tuning (development partition only)
TUNE_FRACTIONS: tuple[float, ...] = (0.30, 0.35, 0.41, 0.45, 0.50, 0.55)
TUNE_SEED_MIN: tuple[float, ...] = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
TUNE_SEED_SD: tuple[float, ...] = (2.0, 3.0)
TUNE_CONTRAST: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5)
TUNE_BANDS: tuple[tuple[float, float], ...] = ((0.9, 1.1), (0.8, 1.25), (0.7, 1.3), (0.6, 1.5), (0.5, 2.0))
TUNE_MARGINS: tuple[float, ...] = (10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 150.0)
TUNE_EXACT_TOLERANCE = 0.03
DEVELOPMENT_PARTITION = "sample"


def _visit_context(job: dict[str, Any]) -> tuple[VisitVolumes, OrganSet, dict[str, Any]]:
    nd, md = Path(job["nifti_dir"]), Path(job["mask_dir"])
    meta = _read_json(nd / "meta.json") or {}
    has_ct = (nd / "ct.nii.gz").exists() and (nd / "ct_on_pet.nii.gz").exists()
    ts_meta = _read_json(md / TOTALSEG_META)
    if ts_meta and ts_meta.get("inputs") != input_fingerprint(meta, has_ct):
        ts_meta = None
    ts_ok = bool(ts_meta and ts_meta.get("status") == "ok" and (md / TOTALSEG_FILE).exists())
    vol = load_visit(nd, use_ct=has_ct)
    organs, _ = derive_organs(vol, md, ts_ok, ts_meta, () if ts_ok else job["atlases"])
    return vol, organs, meta


def _summary_of(cands: CandidateSet, keep: Sequence[int]) -> dict[str, Any]:
    recs = [r for r in cands.records if r["id"] in set(keep)]
    return {"n_lesions": len(recs), "suvmax": max((r["suvmax"] for r in recs), default=0.0),
            "mtv_ml": float(sum(r["volume_ml"] or 0.0 for r in recs))}


def _copy_candidates(c: CandidateSet) -> CandidateSet:
    return CandidateSet(labels=c.labels, records=[{**r, "reasons": list(r["reasons"])} for r in c.records],
                        reference=c.reference, seed_level=c.seed_level, rule_level=c.rule_level, search=c.search,
                        n_seeds=c.n_seeds, voxel_ml=c.voxel_ml)


def _tune_pre_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    vol, organs, _ = _visit_context(job)
    base: SegmentationParams = job["params"]
    ref = compute_reference(vol.suv, organs, vol.spacing, base)
    rows = []
    for frac in TUNE_FRACTIONS:
        cache: dict[float, CandidateSet] = {}
        for smin in TUNE_SEED_MIN:
            for k in TUNE_SEED_SD:
                p = replace(base, adaptive_fraction=frac, seed_suv_min=smin, seed_bloodpool_sd=k)
                level = round(rule_seed_level(ref, p), 6)
                if level not in cache:
                    cache[level] = generate_candidates(vol, organs, p, reference=ref, min_contrast=0.0)
                for mc in TUNE_CONTRAST:
                    cands = _copy_candidates(cache[level])
                    for r in cands.records:
                        if (r["contrast"] or 0.0) < mc:
                            r["reasons"].append("low_contrast_diffuse_uptake")
                    keep, _ = select_pre(cands, p)
                    rows.append({"patient_id": job["patient_id"], "adaptive_fraction": frac, "seed_suv_min": smin,
                                 "seed_bloodpool_sd": k, "min_contrast": mc, "seed_level": level,
                                 **_summary_of(cands, keep)})
    return rows


def _tune_post_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    vol, organs, meta = _visit_context(job)
    base: SegmentationParams = job["params"]
    read = CentralRead.from_form("post", job["form"], (meta.get("suv") or {}).get("mode"))
    if read is None or read.negative:
        return []
    region = None
    if job.get("pre_mask_dir"):
        region, _ = propagated_pretreatment_region(Path(job["pre_mask_dir"]), vol, organs)
    dist = (ndimage.distance_transform_edt(~region, sampling=vol.spacing) if region is not None else None)
    ref = compute_reference(vol.suv, organs, vol.spacing, base)
    rows = []
    for band in TUNE_BANDS:
        p0 = replace(base, read_band=band)
        level = guided_seed_level(rule_seed_level(ref, p0), read, ref, p0)
        cands0 = generate_candidates(vol, organs, p0, seed_level=level, reference=ref,
                                     min_contrast=min(p0.min_contrast, p0.focal_contrast))
        for margin in TUNE_MARGINS:
            p = replace(p0, treated_margin_mm=margin)
            cands = _copy_candidates(cands0)
            treated = dist <= margin if dist is not None else None
            keep, info = select_post_guided(cands, read, treated, p)
            rows.append({"patient_id": job["patient_id"], "band_lo": band[0], "band_hi": band[1],
                         "margin_mm": margin, "matched": bool(info.get("matched")),
                         "treated_region": region is not None, "form_suvmax": read.suvmax,
                         "form_mtv": read.mtv_ml, "form_n_lesions": read.n_lesions, **_summary_of(cands, keep)})
    return rows


def plan_jobs(paths: Paths, *, params: SegmentationParams = DEFAULT_PARAMS,
              patients: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Per-visit job descriptions (as used by :func:`process_visit`) for every converted visit."""
    pool = atlas_pool(paths)
    forms, partitions = load_form_reads(paths)
    jobs = []
    for v in converted_visits(paths, patients):
        pid, visit = v["patient_id"], v["visit"]
        geom = (v["meta"].get("pet") or {}).get("geometry") or {}
        try:
            zext = float(geom["size"][2]) * float(geom["spacing"][2])
        except (KeyError, IndexError, TypeError):
            zext = float("nan")
        jobs.append({"patient_id": pid, "visit": visit, "nifti_dir": v["nifti_dir"],
                     "mask_dir": str(visit_mask_dir(paths, pid, visit)),
                     "atlases": choose_atlases(pool, pid, visit, zext), "params": params,
                     "partition": partitions.get(pid), "form": forms.get((pid, visit)),
                     "pre_mask_dir": str(visit_mask_dir(paths, pid, "pre")) if visit == "post" else None})
    return jobs


def _log_err(a: pd.Series, b: pd.Series) -> float:
    return float(np.median(np.abs(np.log((a.astype(float) + 0.5) / (b.astype(float) + 0.5)))))


def tune(paths: Paths, *, stage: str, workers: int = 2,
         params: SegmentationParams = DEFAULT_PARAMS) -> dict[str, Any]:
    """Select the free lesion-stage parameters on development-partition visits only.

    ``stage='pre'``: contour fraction, seed floor, seed blood-pool SD factor and
    minimum contrast, chosen by the smallest sum of the median absolute log
    ratios of automated to central-read MTV (``log((MTV+0.5)/(read+0.5))``) and
    lesion count (``log((n+1)/(read+1))``).  ``stage='post'`` (requires current pre-treatment
    segmentations): SUVmax band and treated-region margin over read-positive
    post-treatment visits.  The read was made on the same images, so an index
    lesion whose SUVmax lies within ``TUNE_EXACT_TOLERANCE`` of the read is taken
    as the read's lesion and any other in-band match as a likely different
    structure; the configuration maximising correct minus other matches is
    chosen (ties: narrower band, then smaller margin).  Honest-broker visits are
    never loaded.
    The record is merged into ``derived/segmentation_tuning.json``.
    """
    jobs = [j for j in plan_jobs(paths, params=params) if j["partition"] == DEVELOPMENT_PARTITION]
    assert all(j["partition"] == DEVELOPMENT_PARTITION for j in jobs)
    forms = {(j["patient_id"], j["visit"]): j["form"] for j in jobs}
    record = _read_json(paths.derived / TUNING_FILE) or {}
    record.update(partition=DEVELOPMENT_PARTITION, updated=time.time())
    if stage == "pre":
        jobs = [j for j in jobs if j["visit"] == "pre" and j["form"]]
        worker = _tune_pre_worker
    else:
        reads = {(j["patient_id"], j["visit"]): CentralRead.from_form("post", j["form"], None) for j in jobs}
        jobs = [j for j in jobs if j["visit"] == "post" and reads[(j["patient_id"], j["visit"])] is not None
                and not reads[(j["patient_id"], j["visit"])].negative]
        worker = _tune_post_worker
    rows: list[dict[str, Any]] = []
    limit_worker_threads()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs) or 1)),
                             mp_context=worker_context()) as ex:
        for r in ex.map(worker, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    grid = []
    if stage == "pre":
        f = pd.DataFrame([{"patient_id": pid, "form_mtv": (fm or {}).get("mtv_ml"),
                           "form_n": (fm or {}).get("n_lesions")} for (pid, v), fm in forms.items() if v == "pre"])
        df = df.merge(f, on="patient_id", how="inner").dropna(subset=["form_mtv", "form_n"])
        keys = ["adaptive_fraction", "seed_suv_min", "seed_bloodpool_sd", "min_contrast"]
        for vals, g in df.groupby(keys):
            mtv_err = _log_err(g["mtv_ml"], g["form_mtv"])
            n_err = float(np.median(np.abs(np.log((g["n_lesions"] + 1.0) / (g["form_n"] + 1.0)))))
            grid.append({**dict(zip(keys, (float(v) for v in vals))), "n": int(len(g)),
                         "objective": round(mtv_err + n_err, 4), "mtv_log_error": round(mtv_err, 4),
                         "count_log_error": round(n_err, 4),
                         "median_mtv_auto": round(float(g["mtv_ml"].median()), 2),
                         "median_mtv_form": round(float(g["form_mtv"].median()), 2),
                         "median_n_auto": float(g["n_lesions"].median()),
                         "median_n_form": float(g["form_n"].median())})
        best = min(grid, key=lambda r: (r["objective"], r["mtv_log_error"]))
        record["pre"] = {"criterion": ("min median |log((MTV+0.5)/(read MTV+0.5))| + median "
                                       "|log((count+1)/(read count+1))|"),
                         "n_visits": int(df["patient_id"].nunique()), "grid": grid,
                         "selected": {k: best[k] for k in keys}}
    else:
        df["log_ratio"] = np.abs(np.log(df["suvmax"].clip(lower=1e-6) / df["form_suvmax"]))
        df["exact"] = df["matched"] & (df["log_ratio"] <= np.log(1.0 + TUNE_EXACT_TOLERANCE))
        for (lo, hi, margin), g in df.groupby(["band_lo", "band_hi", "margin_mm"]):
            mg = g[g["matched"]]
            n_exact, n_matched = int(g["exact"].sum()), int(g["matched"].sum())
            grid.append({"read_band": [lo, hi], "treated_margin_mm": margin, "n": int(len(g)),
                         "match_rate": round(float(g["matched"].mean()), 4),
                         "n_matched": n_matched, "n_exact": n_exact, "n_inexact": n_matched - n_exact,
                         "net_correct": n_exact - (n_matched - n_exact),
                         "suvmax_abs_log_error": round(float(mg["log_ratio"].median()), 4) if len(mg) else None,
                         "mtv_log_error": round(_log_err(mg["mtv_ml"], mg["form_mtv"]), 4) if len(mg) else None})
        best = min(grid, key=lambda r: (-r["net_correct"], r["read_band"][1] / r["read_band"][0],
                                        r["treated_margin_mm"]))
        record["post"] = {"criterion": (f"max (matches within {TUNE_EXACT_TOLERANCE:.0%} of the read SUVmax) - "
                                        "(other in-band matches), then narrowest band, then smallest margin"),
                          "n_visits": int(df["patient_id"].nunique()) if not df.empty else 0,
                          "n_with_treated_region": int(df.groupby("patient_id")["treated_region"].first().sum())
                          if not df.empty else 0,
                          "grid": grid,
                          "selected": {"read_band": best["read_band"], "treated_margin_mm": best["treated_margin_mm"]}}
    _write_json(paths.derived / TUNING_FILE, record)
    return record


def check_tuning_record(paths: Paths, params: SegmentationParams = DEFAULT_PARAMS) -> list[str]:
    """Differences between the parameters in use and the selection of the tuning record."""
    rec = _read_json(paths.derived / TUNING_FILE) or {}
    issues = []
    for stage in ("pre", "post"):
        for k, v in ((rec.get(stage) or {}).get("selected") or {}).items():
            cur = getattr(params, k)
            if list(np.atleast_1d(cur)) != list(np.atleast_1d(v)):
                issues.append(f"{k}: in use {cur}, selected {v}")
    return issues


def evaluate_atlas_fallback(paths: Paths, n_visits: int = 24, workers: int = 2,
                            seed: int = 0) -> dict[str, Any]:
    """Dice of atlas-transferred organ masks (as used for visits without CT labels) against CT labels.

    Uses visits that have TotalSegmentator labels, hides their CT, and
    transfers labels from other patients' visits (the harder setting) and,
    where available, from the same patient's other visit.
    """
    pool = atlas_pool(paths)
    rng = np.random.default_rng(seed)
    picks = [pool[i] for i in rng.choice(len(pool), size=min(n_visits, len(pool)), replace=False)]
    jobs = [(a, pool) for a in picks]
    rows: list[dict[str, Any]] = []
    limit_worker_threads()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))),
                             mp_context=worker_context()) as ex:
        for r in ex.map(_atlas_eval_worker, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out: dict[str, Any] = {"n_visits": len(picks), "created": time.time()}
    if not df.empty:
        for mode, g in df.groupby("mode"):
            out[str(mode)] = {"n": int(len(g)), **{f"dice_{o}_median": _f(float(g[f"dice_{o}"].median()))
                                                     for o in ("lung_left", "lung_right", "heart", "mediastinum")}}
    _write_json(paths.derived / "segmentation_atlas_eval.json", out)
    return out


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float("nan")


def _atlas_eval_worker(args: tuple[Atlas, list[Atlas]]) -> list[dict[str, Any]]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    target, pool = args
    vol = load_visit(Path(target.nifti_dir), use_ct=True)
    truth = organs_from_labels(labels_on_grid(Path(target.mask_dir) / TOTALSEG_FILE, vol.ref), vol, "totalsegmentator")
    pet_only = VisitVolumes(vol.pet_img, vol.ref, vol.suv, None, None, vol.spacing)
    out = []
    modes = [("other_patients", choose_atlases(pool, target.patient_id, target.visit, target.z_extent_mm,
                                               allow_same_patient=False))]
    same = [a for a in pool if a.patient_id == target.patient_id and a.visit != target.visit]
    if same:
        modes.append(("same_patient", same[:1]))
    for mode, atl in modes:
        try:
            est = organs_from_atlases(pet_only, atl)
        except RuntimeError:
            continue
        out.append({"patient_id": target.patient_id, "visit": target.visit, "mode": mode,
                    **{f"dice_{o}": _dice(truth.masks[o], est.masks[o])
                       for o in ("lung_left", "lung_right", "heart", "mediastinum")}})
    return out


# --------------------------------------------------------------------------- CLI
def run_all(paths: Paths, *, gpus: Sequence[int], per_gpu: int, threads: int, workers: int, mode: str,
            force: bool = False, patients: Sequence[str] | None = None, qc: bool = True) -> dict[str, Any]:
    """Organ labelling, lesion segmentation, summaries, form agreement and QC montages."""
    status = StatusWriter("segment", directory=paths.status)
    result: dict[str, Any] = {}
    for issue in check_tuning_record(paths):
        log.warning("parameter differs from the tuning record: %s", issue)
    try:
        if gpus:
            if not totalseg_available() and totalseg_pending(paths, mode, patients, force):
                raise RuntimeError(
                    "TotalSegmentator is required to label pending CT scans. Install it and retry, "
                    "or explicitly pass --gpus '' to use the fallback masks."
                )
            result["totalseg"] = run_totalseg_parallel(paths, gpus=gpus, per_gpu=per_gpu, mode=mode,
                                                       threads=threads, status=status, patients=patients,
                                                       force=force)
            pending = totalseg_pending(paths, mode, patients)
            if pending:
                raise RuntimeError(
                    f"{len(pending)} CT scans still need organ labels. Check {paths.logs} and rerun "
                    "the segmentation command to retry failed scans."
                )
        else:
            log.warning("GPU labelling disabled. Visits without cached organ labels will use fallback masks.")
        result["segment"] = run_segmentation(paths, workers=workers, force=force, patients=patients,
                                             totalseg_mode=mode, status=status, wait_for_labels=bool(gpus))
        status.set(message="building summaries", extra={"phase": "summaries"})
        index, lesions = build_index(paths)
        result["summary"] = summarise(index)
        result["agreement"] = form_agreement(paths, index)
        if qc:
            from .qc_montage import run_montages
            status.set(message="rendering QC montages", extra={"phase": "qc"})
            result["qc"] = run_montages(paths, workers=workers, force=force)
    except Exception as exc:
        status.fail(f"{type(exc).__name__}: {exc}")
        raise
    status.set(extra={"phase": "done", "summary": result.get("summary"),
                      "agreement": agreement_brief(result.get("agreement") or {})})
    s = result.get("summary", {})
    status.finish(message=f"{s.get('ok', 0)} visits segmented ({s.get('failed', 0)} failed); "
                          f"post zero-lesion fraction {(s.get('post') or {}).get('zero_lesion_fraction')}")
    return result


def agreement_brief(agreement: dict[str, Any]) -> dict[str, Any]:
    """Compact per-partition agreement figures for the status file."""
    out: dict[str, Any] = {}
    for part, blocks in (agreement.get("partitions") or {}).items():
        out[part] = {v: {"n": b.get("n"), "suvmax_rho": (b.get("suvmax") or {}).get("spearman_rho"),
                         "mtv_rho": (b.get("mtv") or {}).get("spearman_rho"),
                         "kappa": (b.get("zero_vs_positive") or {}).get("cohen_kappa")}
                     for v, b in blocks.items() if v in ("pre", "post")}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Organ masks and PET/CT lesion segmentation.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="all stages (labelling on GPUs, segmentation, summaries, QC)")
    r.add_argument("--gpus", default="0", help="GPU indices separated by commas. Use an empty string to "
                                             "skip labelling and allow fallback masks.")
    r.add_argument("--per-gpu", type=int, default=1, help="labelling processes per GPU")
    r.add_argument("--threads", type=int, default=4, help="CPU threads per labelling process")
    r.add_argument("--workers", type=int, default=2, help="CPU processes for segmentation and QC")
    r.add_argument("--no-qc", action="store_true")

    t = sub.add_parser("totalseg", help="label native CTs with TotalSegmentator (one shard)")
    t.add_argument("--shard", default="0/1", help="k/n: process the k-th of n shards")
    t.add_argument("--threads", type=int, default=4)

    sg = sub.add_parser("segment", help="CPU stage only (organ masks, lesions) plus summaries")
    sg.add_argument("--workers", type=int, default=2)

    sub.add_parser("agreement", help="rebuild summaries and the form agreement only")

    tu = sub.add_parser("tune", help="select free lesion-stage parameters on development-partition visits")
    tu.add_argument("--stage", choices=("pre", "post"), required=True)
    tu.add_argument("--workers", type=int, default=2)

    ev = sub.add_parser("evaluate-fallback", help="Dice of atlas-transferred organ masks against CT labels")
    ev.add_argument("--n-visits", type=int, default=24)
    ev.add_argument("--workers", type=int, default=2)

    for sp in (r, t, sg):
        sp.add_argument("--mode", choices=("fast", "full"), default="fast",
                        help="TotalSegmentator resolution (fast: 3 mm model)")
        sp.add_argument("--patients", nargs="*", default=None)
        sp.add_argument("--force", action="store_true", help="recompute outputs that are current")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    paths = get_paths()
    if args.cmd == "totalseg":
        k, n = (int(x) for x in args.shard.split("/"))
        counts = run_totalseg_shard(paths, shard=k, n_shards=n, mode=args.mode, threads=args.threads,
                                    patients=args.patients, force=args.force)
        print(json.dumps(dict(counts)))
    elif args.cmd == "run":
        gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
        res = run_all(paths, gpus=gpus, per_gpu=args.per_gpu, threads=args.threads, workers=args.workers,
                      mode=args.mode, force=args.force, patients=args.patients, qc=not args.no_qc)
        print(json.dumps({k: res.get(k) for k in ("summary", "agreement")}, indent=1, default=_json_default))
    elif args.cmd == "segment":
        status = StatusWriter("segment", directory=paths.status)
        res = run_segmentation(paths, workers=args.workers, force=args.force, patients=args.patients,
                               totalseg_mode=args.mode, status=status, wait_for_labels=True)
        if res["visits_waiting_for_labels"]:
            log.warning("%d visits skipped pending CT labelling. Use the run command to generate labels.",
                        res["visits_waiting_for_labels"])
        index, _ = build_index(paths)
        summary = summarise(index)
        agreement = form_agreement(paths, index)
        status.set(extra={"phase": "done", "summary": summary, "agreement": agreement_brief(agreement)})
        status.finish(message=f"{summary.get('ok', 0)} visits segmented")
        print(json.dumps({"run": res, "summary": summary}, indent=1, default=_json_default))
    elif args.cmd == "agreement":
        index, _ = build_index(paths)
        for issue in check_tuning_record(paths):
            log.warning("parameter differs from the tuning record: %s", issue)
        print(json.dumps({"summary": summarise(index), "agreement": form_agreement(paths, index)}, indent=1,
                         default=_json_default))
    elif args.cmd == "tune":
        rec = tune(paths, stage=args.stage, workers=args.workers)
        print(json.dumps({k: v for k, v in (rec.get(args.stage) or {}).items()}, indent=1, default=_json_default))
    elif args.cmd == "evaluate-fallback":
        print(json.dumps(evaluate_atlas_fallback(paths, n_visits=args.n_visits, workers=args.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
