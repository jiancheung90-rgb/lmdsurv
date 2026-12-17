"""DICOM to NIfTI conversion of the selected PET/CT pair of every visit.

For each ready row of ``visits.parquet`` this module writes::

    <nifti>/<PatientID>/<visit>/pet_suv.nii.gz    float32 body-weight SUV on the native PET grid
    <nifti>/<PatientID>/<visit>/ct.nii.gz         int16 Hounsfield units on the native CT grid
    <nifti>/<PatientID>/<visit>/ct_on_pet.nii.gz  float32 HU resampled to the PET grid (cubic B-spline)
    <nifti>/<PatientID>/<visit>/meta.json         series identifiers, geometry, SUV factors, QC

Spatial metadata (origin, spacing, direction cosines) are taken from the DICOM
headers so that PET and CT stay in the scanner's patient coordinate system.
Slices are ordered along the slice normal, duplicate positions are dropped and
non-uniformly spaced stacks are interpolated onto a uniform axial grid.

SUV quantification follows :mod:`lmdsurv.data.suv`.  Every visit receives a
``meta.json`` whose ``status`` is ``ok`` (images written), ``excluded`` (PET
not quantifiable or native SUV implausible) or ``failed`` (conversion error).
A summary of all ``meta.json`` files is written to
``derived/nifti_index.parquet``.

Usage::

    python -m lmdsurv.data.convert --workers 2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from scipy import ndimage

from .. import __version__
from ..config import Paths, get_paths
from ..status import StatusWriter
from . import worker_context
from . import suv as suvmod
from .dicom_audit import list_dicom_files, stack_geometry

log = logging.getLogger("lmdsurv.data.convert")

CONVERT_VERSION = 4
HU_AIR = -1024.0
HU_MAX = 3071.0
CT_BODY_HU = -400.0
PET_BODY_SUV = 0.3
PET_CT_CENTROID_TOLERANCE_MM = 20.0
PET_CT_BODY_DICE_MIN = 0.7
FORM_WEIGHT_TOLERANCE = 0.10
FORM_DOSE_TOLERANCE = 0.20
FORM_UPTAKE_TOLERANCE_MIN = 15.0


# --------------------------------------------------------------------------- volume loading
@dataclass
class LoadedVolume:
    """A DICOM image stack as a float32 array plus its geometry."""

    array: np.ndarray                       # (z, y, x), rescaled values
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]     # (x, y, z) in mm
    direction: tuple[float, ...]            # row-major 3x3
    datasets: list[pydicom.Dataset]         # headers of the slices actually used, in z order
    flags: list[str] = field(default_factory=list)

    def to_sitk(self, dtype: type = np.float32) -> sitk.Image:
        img = sitk.GetImageFromArray(self.array.astype(dtype, copy=False))
        img.SetOrigin(self.origin)
        img.SetSpacing(self.spacing)
        img.SetDirection(self.direction)
        return img


def read_volume(series_dir: Path, *, modality: str) -> LoadedVolume:
    """Read a single-frame DICOM series into a geometry-preserving volume.

    For CT, voxels equal to ``PixelPaddingValue`` are set to air and values are
    clipped to ``[-1024, 3071]`` HU.  For PET, the returned values are the
    rescaled stored values (activity, counts or SUV depending on ``Units``).
    """
    files = list_dicom_files(series_dir)
    if not files:
        raise FileNotFoundError(f"no DICOM files in {series_dir}")
    datasets = [pydicom.dcmread(f) for f in files]
    if any(int(getattr(d, "NumberOfFrames", 1) or 1) > 1 for d in datasets):
        raise ValueError("multi-frame series are not supported")
    geom, order = stack_geometry(datasets)
    if geom.n_slices < 2:
        raise ValueError(f"series has {geom.n_slices} usable slices")
    flags: list[str] = []
    if geom.n_duplicates:
        flags.append(f"{modality.lower()}_duplicate_slices_dropped:{geom.n_duplicates}")
    if geom.n_other_geometry:
        flags.append(f"{modality.lower()}_mixed_geometry_files_dropped:{geom.n_other_geometry}")
    if geom.gantry_tilt_deg is not None and geom.gantry_tilt_deg > 1.0:
        flags.append(f"{modality.lower()}_gantry_tilt")
    sel = [datasets[i] for i in order]
    slices = []
    for d in sel:
        px = d.pixel_array.astype(np.float32)
        slope = float(getattr(d, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(d, "RescaleIntercept", 0.0) or 0.0)
        out = px * slope + inter
        if modality == "CT":
            pad = getattr(d, "PixelPaddingValue", None)
            if pad is not None:
                out[px == float(pad)] = HU_AIR
            np.clip(out, HU_AIR, HU_MAX, out=out)
        slices.append(out)
    arr = np.stack(slices, axis=0)

    iop = np.array([float(x) for x in sel[0].ImageOrientationPatient])
    row, col = iop[:3], iop[3:]
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)
    pos = np.array([[float(x) for x in d.ImagePositionPatient] for d in sel])
    proj = pos @ normal
    ps = [float(x) for x in sel[0].PixelSpacing]      # (row spacing = dy, column spacing = dx)
    dz = float(np.median(np.diff(proj)))
    if not geom.spacing_uniform:
        arr, proj = _resample_uniform_z(arr, proj, dz)
        flags.append(f"{modality.lower()}_resampled_to_uniform_z")
    # The first slice position along the normal defines the origin (also after z resampling,
    # whose grid starts at the first slice).
    origin = tuple(float(x) for x in pos[0])
    direction = (row[0], col[0], normal[0], row[1], col[1], normal[1], row[2], col[2], normal[2])
    return LoadedVolume(array=arr, origin=origin, spacing=(ps[1], ps[0], dz),
                        direction=tuple(float(x) for x in direction), datasets=sel, flags=flags)


def _resample_uniform_z(arr: np.ndarray, proj: np.ndarray, dz: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of a stack with irregular slice positions onto a uniform grid."""
    n = int(round((proj[-1] - proj[0]) / dz)) + 1
    target = proj[0] + dz * np.arange(n)
    hi = np.clip(np.searchsorted(proj, target, side="left"), 1, len(proj) - 1)
    lo = hi - 1
    w = ((target - proj[lo]) / np.maximum(proj[hi] - proj[lo], 1e-6)).astype(np.float32)
    w = np.clip(w, 0.0, 1.0)[:, None, None]
    out = arr[lo] * (1.0 - w) + arr[hi] * w
    return out.astype(np.float32), target


def geometry_dict(img: sitk.Image) -> dict[str, Any]:
    return {"size": list(img.GetSize()), "spacing": [float(x) for x in img.GetSpacing()],
            "origin": [float(x) for x in img.GetOrigin()], "direction": [float(x) for x in img.GetDirection()]}


def resample_to_reference(moving: sitk.Image, reference: sitk.Image, *, interpolator: int = sitk.sitkBSpline,
                          default: float = HU_AIR) -> sitk.Image:
    """Resample ``moving`` onto the grid of ``reference`` (identity transform, physical space)."""
    return sitk.Resample(moving, reference, sitk.Transform(), interpolator, default, sitk.sitkFloat32)


# --------------------------------------------------------------------------- QC helpers
def _fill_slices(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[0]):
        if mask[z].any():
            out[z] = ndimage.binary_fill_holes(mask[z])
    return out


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def body_masks(suv: np.ndarray, ct_on_pet: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """PET-derived and (if available) CT-derived body masks on the PET grid."""
    pet_body = _fill_slices(_largest_component(ndimage.binary_opening(suv > PET_BODY_SUV, iterations=1)))
    ct_body = None
    if ct_on_pet is not None:
        ct_body = _fill_slices(_largest_component(ndimage.binary_opening(ct_on_pet > CT_BODY_HU, iterations=1)))
    return pet_body, ct_body


def pet_ct_alignment(pet_body: np.ndarray, ct_body: np.ndarray, spacing_xyz: Sequence[float]
                     ) -> tuple[dict[str, float], list[str]]:
    """Agreement of PET and CT body outlines on the slices covered by both."""
    flags: list[str] = []
    zs = np.where(ct_body.any(axis=(1, 2)) & pet_body.any(axis=(1, 2)))[0]
    if zs.size < 5:
        return {"n_common_slices": float(zs.size)}, ["pet_ct_overlap_too_small"]
    p, c = pet_body[zs], ct_body[zs]
    inter = np.logical_and(p, c).sum()
    dice = float(2 * inter / max(p.sum() + c.sum(), 1))
    sx, sy, sz = spacing_xyz
    cp = np.array(ndimage.center_of_mass(p)) * np.array([sz, sy, sx])
    cc = np.array(ndimage.center_of_mass(c)) * np.array([sz, sy, sx])
    d = cp - cc
    # Inplane offset only: the z-centroid depends on how far each body outline extends.
    inplane = float(np.hypot(d[1], d[2]))
    if inplane > PET_CT_CENTROID_TOLERANCE_MM:
        flags.append("pet_ct_inplane_offset_large")
    if dice < PET_CT_BODY_DICE_MIN:
        flags.append("pet_ct_body_overlap_low")
    return {"n_common_slices": float(zs.size), "body_dice": dice, "inplane_centroid_offset_mm": inplane,
            "dx_mm": float(d[2]), "dy_mm": float(d[1])}, flags


def _rel_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return None
    return float(a / b - 1.0)


def _clean(v: Any) -> Any:
    """Convert pandas/numpy scalars to JSON-friendly Python values."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


# --------------------------------------------------------------------------- one visit
def visit_dir(paths: Paths, patient_id: str, visit: str) -> Path:
    return paths.nifti / patient_id / visit


def is_converted(out_dir: Path, row: dict[str, Any]) -> bool:
    """Whether ``out_dir`` already holds a current conversion of this visit's series."""
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        return False
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("convert_version") != CONVERT_VERSION or meta.get("status") not in ("ok", "excluded"):
        return False
    if (meta.get("pet") or {}).get("series_uid") != row.get("pet_series_uid"):
        return False
    if ((meta.get("ct") or {}).get("series_uid") or None) != (row.get("ct_series_uid") or None):
        return False
    if meta["status"] == "ok" and not (out_dir / "pet_suv.nii.gz").exists():
        return False
    return True


def convert_visit(row: dict[str, Any], nifti_root: str | Path) -> dict[str, Any]:
    """Convert one visit; always writes ``meta.json`` and returns it."""
    row = {k: _clean(v) for k, v in row.items()}
    pid, visit = row["patient_id"], row["visit"]
    out_dir = Path(nifti_root) / pid / visit
    tmp_dir = out_dir.parent / f".{visit}.tmp{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    t0 = time.time()
    meta: dict[str, Any] = {
        "patient_id": pid, "visit": visit, "case_number": row.get("case_number"),
        "offset_days": row.get("offset_days"), "interval_days": row.get("interval_days"),
        "visit_source": row.get("visit_source"), "convert_version": CONVERT_VERSION,
        "lmdsurv_version": __version__, "created": t0, "status": "failed",
        "qc_flags": [f for f in (row.get("qc_flags") or "").split(";") if f],
        "pet": {"series_uid": row.get("pet_series_uid"), "study_uid": row.get("pet_study_uid"),
                "description": row.get("pet_description")},
        "ct": {"series_uid": row.get("ct_series_uid"), "study_uid": row.get("ct_study_uid"),
               "description": row.get("ct_description")} if row.get("ct_series_uid") else None,
    }
    try:
        _convert_into(row, tmp_dir, meta)
    except Exception as exc:  # noqa: BLE001 - recorded in meta.json
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc(limit=5)
    meta["elapsed_s"] = round(time.time() - t0, 2)
    meta["qc_flags"] = suvmod.merge_flags(meta["qc_flags"])
    with open(tmp_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp_dir, out_dir)
    return meta


def _convert_into(row: dict[str, Any], out: Path, meta: dict[str, Any]) -> None:
    flags: list[str] = meta["qc_flags"]
    # ---------------------------------------------------------------- PET
    pet_vol = read_volume(Path(row["pet_series_dir"]), modality="PT")
    flags += pet_vol.flags
    qmeta = suvmod.PetQuantMeta.from_datasets(pet_vol.datasets)
    height_cm = row.get("form_height_cm")
    sex = qmeta.sex or suvmod.normalise_sex(row.get("manifest_sex"))
    res = suvmod.compute_suv(qmeta, weight_fallback_kg=row.get("form_weight_kg"),
                             height_fallback_m=(height_cm / 100.0) if height_cm else None, sex_fallback=sex,
                             dose_reference_mbq=row.get("form_dose_mbq"))
    flags += res.flags
    meta["pet"].update({
        "manufacturer": qmeta.manufacturer, "model": qmeta.model, "units": qmeta.units,
        "decay_correction": qmeta.decay_correction, "corrected_image": list(qmeta.corrected_image),
        "radiopharmaceutical": qmeta.radiopharmaceutical, "radionuclide": qmeta.radionuclide,
        "series_time": suvmod.format_tod(qmeta.series_time),
        "acquisition_time": suvmod.format_tod(qmeta.acquisition_time),
        "injection_time": suvmod.format_tod(qmeta.injection_time),
        "n_slices": int(pet_vol.array.shape[0]),
        "reconstruction_method": str(pet_vol.datasets[0].get("ReconstructionMethod", "") or ""),
    })
    meta["suv"] = res.to_dict()
    meta["uptake_min"] = res.uptake_min
    meta["scanner"] = {"manufacturer": qmeta.manufacturer, "model": qmeta.model,
                       "software": str(pet_vol.datasets[0].get("SoftwareVersions", "") or "")}
    # Cross-check with the PET technical form.
    xc: dict[str, Any] = {"form_weight_kg": row.get("form_weight_kg"), "form_dose_mbq": row.get("form_dose_mbq"),
                          "form_uptake_min": row.get("form_uptake_min")}
    xc["weight_rel_diff"] = _rel_diff(qmeta.weight_kg, row.get("form_weight_kg")) if qmeta.weight_kg else None
    xc["dose_rel_diff"] = _rel_diff((res.injected_dose_bq or 0) / 1e6 or None, row.get("form_dose_mbq"))
    xc["uptake_diff_min"] = (res.uptake_min - row["form_uptake_min"]
                             if res.uptake_min is not None and row.get("form_uptake_min") is not None else None)
    if xc["weight_rel_diff"] is not None and abs(xc["weight_rel_diff"]) > FORM_WEIGHT_TOLERANCE:
        flags.append("weight_disagrees_form")
    if xc["dose_rel_diff"] is not None and abs(xc["dose_rel_diff"]) > FORM_DOSE_TOLERANCE:
        flags.append("dose_disagrees_form")
    if xc["uptake_diff_min"] is not None and abs(xc["uptake_diff_min"]) > FORM_UPTAKE_TOLERANCE_MIN:
        flags.append("uptake_disagrees_form")
    meta["form_crosscheck"] = xc

    pet_img_raw = pet_vol.to_sitk()
    meta["pet"]["geometry"] = geometry_dict(pet_img_raw)
    if not res.quantitative:
        meta["status"] = "excluded"
        meta["exclusion_reason"] = "pet_not_quantifiable"
        return
    factors = np.asarray(res.slice_factors, dtype=np.float32)
    if factors.shape[0] != pet_vol.array.shape[0]:
        # Uniform-z interpolation changed the slice count: interpolate the factors as well.
        factors = np.interp(np.arange(pet_vol.array.shape[0]),
                            np.linspace(0, pet_vol.array.shape[0] - 1, factors.shape[0]), factors).astype(np.float32)
    suv = (pet_vol.array * factors[:, None, None]).astype(np.float32)
    pet_img = sitk.GetImageFromArray(suv)
    pet_img.CopyInformation(pet_img_raw)

    # ---------------------------------------------------------------- CT
    ct_arr_on_pet = None
    if row.get("ct_series_uid"):
        ct_vol = read_volume(Path(row["ct_series_dir"]), modality="CT")
        flags += ct_vol.flags
        ct_img = ct_vol.to_sitk(np.float32)
        ct_on_pet = resample_to_reference(ct_img, pet_img, interpolator=sitk.sitkBSpline, default=HU_AIR)
        ct_arr_on_pet = np.clip(sitk.GetArrayFromImage(ct_on_pet), HU_AIR, HU_MAX).astype(np.float32)
        ct_on_pet_clipped = sitk.GetImageFromArray(ct_arr_on_pet)
        ct_on_pet_clipped.CopyInformation(pet_img)
        ct_i16 = sitk.GetImageFromArray(np.rint(ct_vol.array).astype(np.int16))
        ct_i16.CopyInformation(ct_img)
        sitk.WriteImage(ct_i16, str(out / "ct.nii.gz"), useCompression=True)
        sitk.WriteImage(ct_on_pet_clipped, str(out / "ct_on_pet.nii.gz"), useCompression=True)
        d0 = ct_vol.datasets[0]
        meta["ct"].update({
            "manufacturer": str(d0.get("Manufacturer", "") or ""), "model": str(d0.get("ManufacturerModelName", "") or ""),
            "kernel": str(d0.get("ConvolutionKernel", "") or ""), "kvp": suvmod._to_float(d0.get("KVP")),  # noqa: SLF001
            "slice_thickness": suvmod._to_float(d0.get("SliceThickness")),  # noqa: SLF001
            "contrast_agent": str(d0.get("ContrastBolusAgent", "") or "") or None,
            "coverage_of_pet": row.get("ct_coverage"), "same_study": row.get("ct_same_study"),
            "same_frame_of_reference": row.get("ct_same_frame_of_reference"),
            "geometry": geometry_dict(ct_img), "n_slices": int(ct_vol.array.shape[0]),
        })
        meta["ct_on_pet"] = {"interpolator": "bspline3", "default_hu": HU_AIR, "geometry": geometry_dict(ct_on_pet)}
    else:
        flags.append("no_ct")

    # ---------------------------------------------------------------- QC
    pet_body, ct_body = body_masks(suv, ct_arr_on_pet)
    body = pet_body
    if ct_body is not None and ct_body.sum() > 1000:
        zs = ct_body.any(axis=(1, 2))
        body = ct_body.copy()
        body[~zs] = pet_body[~zs]          # outside CT coverage fall back to the PET outline
        align, aflags = pet_ct_alignment(pet_body, ct_body, pet_img.GetSpacing())
        meta["pet_ct_alignment"] = align
        flags += aflags
    stats, sflags = suvmod.suv_sanity(suv, body)
    meta["suv_stats_body"] = stats
    flags += sflags
    if res.sul_ratio is not None and "p999" in stats:
        meta["sul_stats_body"] = {k: stats[k] * res.sul_ratio for k in ("p50", "p95", "p99", "p999", "max")}
    plausible = not any(f in sflags for f in ("suv_p999_implausible", "suv_body_median_implausible",
                                                "suv_body_too_small"))
    meta["suv_plausible"] = plausible
    if res.mode == suvmod.MODE_NATIVE and not plausible:
        meta["status"] = "excluded"
        meta["exclusion_reason"] = "native_suv_implausible"
        return
    sitk.WriteImage(pet_img, str(out / "pet_suv.nii.gz"), useCompression=True)
    meta["status"] = "ok"


def _worker(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    row, root = args
    try:
        return convert_visit(row, root)
    except Exception as exc:  # noqa: BLE001
        return {"patient_id": row.get("patient_id"), "visit": row.get("visit"), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- index
def build_nifti_index(paths: Paths) -> pd.DataFrame:
    """Flatten every ``meta.json`` under the NIfTI root into one table."""
    rows = []
    for mp in sorted(paths.nifti.glob("*/*/meta.json")):
        try:
            with open(mp) as f:
                m = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        suv = m.get("suv") or {}
        st = m.get("suv_stats_body") or {}
        al = m.get("pet_ct_alignment") or {}
        rows.append({
            "patient_id": m.get("patient_id"), "visit": m.get("visit"), "status": m.get("status"),
            "exclusion_reason": m.get("exclusion_reason"), "error": m.get("error"),
            "offset_days": m.get("offset_days"), "interval_days": m.get("interval_days"),
            "pet_series_uid": (m.get("pet") or {}).get("series_uid"),
            "ct_series_uid": (m.get("ct") or {}).get("series_uid") if m.get("ct") else None,
            "has_ct": (Path(mp).parent / "ct_on_pet.nii.gz").exists(),
            "manufacturer": (m.get("pet") or {}).get("manufacturer"), "model": (m.get("pet") or {}).get("model"),
            "units": (m.get("pet") or {}).get("units"), "suv_mode": suv.get("mode"),
            "suv_weight_source": suv.get("weight_source"), "weight_kg": suv.get("weight_kg"),
            "sul_ratio": suv.get("sul_ratio"), "uptake_min": m.get("uptake_min"),
            "suv_plausible": m.get("suv_plausible"), "suv_p50": st.get("p50"), "suv_p99": st.get("p99"),
            "suv_p999": st.get("p999"), "suv_max": st.get("max"),
            "pet_ct_body_dice": al.get("body_dice"), "pet_ct_offset_mm": al.get("inplane_centroid_offset_mm"),
            "qc_flags": ";".join(m.get("qc_flags") or []), "path": str(Path(mp).parent),
        })
    df = pd.DataFrame(rows)
    out = paths.derived / "nifti_index.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return df


def summarise(index: pd.DataFrame, visits: pd.DataFrame) -> dict[str, Any]:
    """QC summary of the conversion state."""
    if index.empty:
        return {"converted_visits": 0}
    ok = index[index["status"] == "ok"]
    per = ok.groupby("patient_id")["visit"].apply(set)
    return {
        "visits_total": int(len(visits)), "visits_ready": int(visits["ready"].sum()) if len(visits) else 0,
        "meta_written": int(len(index)),
        "status": {k: int(v) for k, v in Counter(index["status"]).items()},
        "patients_ok": int(ok["patient_id"].nunique()),
        "patients_pre_only": int(sum(v == {"pre"} for v in per)),
        "patients_pre_post": int(sum(v == {"pre", "post"} for v in per)),
        "patients_post_only": int(sum(v == {"post"} for v in per)),
        "suv_mode": {str(k): int(v) for k, v in Counter(ok["suv_mode"]).items()},
        "weight_from_form": int((ok["suv_weight_source"] == "form").sum()),
        "with_ct": int(ok["has_ct"].sum()),
        "suv_implausible": int((~ok["suv_plausible"].fillna(False).astype(bool)).sum()),
        "flagged_uptake": int(ok["qc_flags"].str.contains("uptake_time_out_of_range").sum()),
        "flagged_alignment": int(ok["qc_flags"].str.contains("pet_ct_").sum()),
        "exclusion_reasons": {str(k): int(v) for k, v in Counter(index["exclusion_reason"].dropna()).items()},
    }


def remove_stale_outputs(paths: Paths, visits: pd.DataFrame, patients: Sequence[str] | None = None) -> int:
    """Delete converted visits that no longer correspond to a visit with a selected PET series."""
    valid = {(r["patient_id"], r["visit"]) for r in visits.to_dict("records") if r.get("pet_series_uid")}
    n = 0
    for mp in paths.nifti.glob("*/*/meta.json"):
        pid, visit = mp.parent.parent.name, mp.parent.name
        if patients and pid not in patients:
            continue
        if (pid, visit) not in valid:
            log.info("removing stale conversion %s %s", pid, visit)
            shutil.rmtree(mp.parent)
            n += 1
    return n


# --------------------------------------------------------------------------- CLI
def run_conversion(paths: Paths, *, workers: int = 2, force: bool = False,
                   patients: Sequence[str] | None = None) -> dict[str, Any]:
    """Convert every ready visit that is not yet converted."""
    vpath = paths.derived / "visits.parquet"
    if not vpath.exists():
        raise FileNotFoundError(f"{vpath} not found; run lmdsurv.data.dicom_audit first")
    visits = pd.read_parquet(vpath)
    if patients:
        visits = visits[visits["patient_id"].isin(patients)]
    ready = visits[visits["ready"].astype(bool)]
    removed = remove_stale_outputs(paths, pd.read_parquet(vpath), patients=patients)
    todo = [r for r in ready.to_dict("records")
            if force or not is_converted(visit_dir(paths, r["patient_id"], r["visit"]), r)]
    status = StatusWriter("convert", total=len(todo), directory=paths.status)
    status.set(message=f"{len(todo)} visits to convert", extra={
        "visits_total": int(len(visits)), "visits_ready": int(len(ready)),
        "visits_pending": int(len(visits) - len(ready)), "stale_removed": removed})
    log.info("conversion: %d visits, %d ready, %d to convert", len(visits), len(ready), len(todo))
    counts: Counter[str] = Counter()
    try:
        if todo:
            with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))),
                                     mp_context=worker_context()) as ex:
                futs = {ex.submit(_worker, (r, str(paths.nifti))): r for r in todo}
                for fut in as_completed(futs):
                    m = fut.result()
                    counts[m.get("status", "failed")] += 1
                    if m.get("status") == "failed":
                        log.warning("%s %s failed: %s", m.get("patient_id"), m.get("visit"), m.get("error"))
                    status.step(message=f"{m.get('patient_id')} {m.get('visit')} {m.get('status')}",
                                **{f"n_{k}": v for k, v in counts.items()})
        index = build_nifti_index(paths)
        summary = summarise(index, visits)
    except Exception as exc:
        status.fail(f"{type(exc).__name__}: {exc}")
        raise
    status.set(extra={"summary": summary})
    status.finish(message=f"converted {sum(counts.values())} visits this run; "
                          f"{summary.get('meta_written', 0)} visits on disk")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert selected PET/CT DICOM series to NIfTI (SUV / HU).")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="re-convert visits that are already converted")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_conversion(get_paths(), workers=args.workers, force=args.force, patients=args.patients)
    log.info("conversion summary: %s", json.dumps(summary))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
