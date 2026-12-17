"""Region crops for the deep-learning inputs (seven regions per patient visit).

For every segmented visit (``<masks>/<PatientID>/<visit>/segmentation.json`` with status
``ok``) this module resamples PET, CT and region masks onto small isotropic grids and writes
``<crops>/<PatientID>/<visit>/<region>.npz`` for every region in
:data:`lmdsurv.config.REGIONS`, together with a ``crops.json`` manifest:

=================  ========================================================================
``lesion``         one 48^3 crop at 2 mm per lesion instance, centred on the instance's
                   bounding box, stacked as ``[n, 48, 48, 48]``; the grid spacing is
                   enlarged (isotropically) only for instances larger than the field of view
``tumour_burden``  one 64^3 crop centred on the bounding box of the lesion union and scaled
                   to contain it; mask = lesion union
``lung_ipsi``      ipsilateral lung (side of the pretreatment primary lesion, see
``lung_contra``    :func:`ipsilateral_side`; fixed for both visits) and contralateral lung,
                   64^3 crops scaled to fit each lung
``heart``          heart (crop covers the CT heart and its PET-aligned copy), 64^3
``mediastinum``    mediastinum, 64^3
``thorax``         body within the axial slab of the thoracic organs (+15 mm), 64^3
=================  ========================================================================

Geometry. Every crop is a cubic, axis-aligned (LPS) grid of ``size^3`` voxels with isotropic
spacing ``max(2 mm, (largest bounding-box extent + 2 * margin) / size)``; organ and burden
crops are therefore always 64^3 and contain the whole structure. PET is resampled linearly,
CT with cubic B-splines from the native CT series (the PET-grid CT is used when the native
series is unavailable), masks with nearest-neighbour interpolation. A Gaussian anti-aliasing
filter (``sigma = 0.5 * sqrt(s_crop^2 - s_image^2)`` per axis) is applied whenever the crop
grid is coarser than the source image.

Intensities. PET is stored in SUV clipped to ``[0, max(p99.5 within body, 30)]`` per visit;
CT in HU clipped to the soft-tissue window ``[-1000, 1000]`` (``ct``) and, for the lung
regions, to the lung window ``[-1200, 400]`` (``ct_lung``). Visits without CT store CT filled
with the lower window bound and ``ct_available = False``. Untruncated SUV statistics measured
on the native PET grid are stored as ``region_stats`` (names in ``region_stat_names``).

Observation semantics. A post-treatment visit without residual lesion has an observed
``lesion`` region with zero instances and an unobserved ``tumour_burden`` region (written with
``observed = False``). Organ regions with an empty mask are unobserved. Missing visits get no
directory at all.

Array keys of one non-lesion ``.npz``::

    pet, ct [, ct_lung]   float32 [S, S, S]
    mask                  uint8   [S, S, S]
    observed, ct_available            bool scalars
    spacing               float64 [3]   crop spacing (z, y, x) in mm
    origin                float64 [3]   LPS position (mm) of voxel [0, 0, 0], array-axis order (z, y, x)
    bbox                  int64   [6]   region bounding box on the stored PET grid, voxel
                                        indices (z0, z1, y0, y1, x0, x1), end exclusive
    crop_box_pet          float64 [6]   PET continuous-index range covered by the crop (same order)
    pet_clip_suv          float64 scalar
    region_stat_names / region_stats    untruncated region statistics
    region, visit, patient_id           str scalars; flags str [k]; crops_version int

``lesion.npz`` stacks ``pet``, ``ct``, ``mask`` over instances (``[n, 48, 48, 48]``) and adds
length-``n`` per-instance arrays ``label``, ``suvmax``, ``suvpeak``, ``suvmean``, ``mtv_ml``,
``tlg``, ``hu_mean``, ``n_voxels``, ``laterality``, ``compartment``, ``fov_scaled`` and
``instance_spacing`` / ``instance_origin`` / ``instance_bbox`` (``[n, 3]`` / ``[n, 3]`` /
``[n, 6]``); ``spacing`` holds the nominal 2 mm lesion spacing.

CLI::

    python -m lmdsurv.data.crops [--patients ID ...] [--workers 2] [--force]

The command is idempotent: a visit is skipped when its manifest records the current crop
version and an unchanged input fingerprint. ``derived/crops_index.parquet`` (one row per
visit-region) is rebuilt from the manifests after every run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from ..config import (CROP_SIZE_LESION, CROP_SIZE_ORGAN, CROP_SPACING_MM, CT_LUNG_WINDOW, CT_SOFT_TISSUE_WINDOW,
                      PET_SUV_CLIP_MIN, REGIONS, VISITS, Paths, get_paths, normalize_patient_id)
from ..status import StatusWriter

log = logging.getLogger("lmdsurv.data.crops")

#: Version of the crop layout; bump to invalidate existing crops.
CROPS_VERSION = 1
MANIFEST = "crops.json"
LUNG_REGIONS = ("lung_ipsi", "lung_contra")
LATERAL_SIDES = ("left", "right")
#: Statistic names stored in ``region_stats`` for organ, thorax and burden regions.
REGION_STAT_NAMES = ("n_voxels", "volume_ml", "suvmean", "suvmax", "suvp95", "hu_mean")
#: Additional patient-level statistics stored for ``lesion`` and ``tumour_burden``.
BURDEN_STAT_NAMES = ("lesion_count", "mtv_ml", "suvmax", "suvpeak", "suvmean", "tlg")
HU_FILL_PET_GRID = -1024.0


@dataclass(frozen=True)
class CropParams:
    """Crop geometry and intensity settings."""

    organ_size: int = CROP_SIZE_ORGAN
    lesion_size: int = CROP_SIZE_LESION
    min_spacing_mm: float = CROP_SPACING_MM
    organ_margin_mm: float = 8.0
    lesion_margin_mm: float = 8.0
    thorax_slab_margin_mm: float = 15.0
    pet_clip_percentile: float = 99.5
    pet_clip_min: float = PET_SUV_CLIP_MIN
    ct_window: tuple[float, float] = CT_SOFT_TISSUE_WINDOW
    ct_lung_window: tuple[float, float] = CT_LUNG_WINDOW

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=list).encode()
        return hashlib.sha1(blob).hexdigest()[:12]


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class CropGrid:
    """Cubic, axis-aligned crop grid in LPS physical space."""

    center_xyz: tuple[float, float, float]
    spacing: float
    size: int

    @property
    def origin_xyz(self) -> np.ndarray:
        return np.asarray(self.center_xyz, dtype=float) - 0.5 * (self.size - 1) * self.spacing

    def reference(self) -> sitk.Image:
        ref = sitk.Image([self.size] * 3, sitk.sitkUInt8)
        ref.SetSpacing([self.spacing] * 3)
        ref.SetOrigin([float(v) for v in self.origin_xyz])
        ref.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        return ref

    def physical_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper physical corners (x, y, z) of the crop's voxel extent."""
        lo = self.origin_xyz - 0.5 * self.spacing
        return lo, lo + self.size * self.spacing


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int, int, int] | None:
    """Bounding box ``(z0, z1, y0, y1, x0, x1)`` (end exclusive) of a 3-D mask, ``None`` if empty."""
    if not mask.any():
        return None
    out: list[int] = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        nz = np.flatnonzero(mask.any(axis=other))
        out.extend((int(nz[0]), int(nz[-1]) + 1))
    return tuple(out)  # type: ignore[return-value]


def bbox_physical(img: sitk.Image, bbox: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned physical extent (x, y, z) of an index bounding box including voxel size."""
    z0, z1, y0, y1, x0, x1 = bbox
    corners = []
    for x in (x0 - 0.5, x1 - 0.5):
        for y in (y0 - 0.5, y1 - 0.5):
            for z in (z0 - 0.5, z1 - 0.5):
                corners.append(img.TransformContinuousIndexToPhysicalPoint((float(x), float(y), float(z))))
    pts = np.asarray(corners, dtype=float)
    return pts.min(axis=0), pts.max(axis=0)


def fit_grid(lo: np.ndarray, hi: np.ndarray, size: int, min_spacing: float, margin_mm: float) -> CropGrid:
    """Smallest cubic grid of ``size`` voxels (spacing >= ``min_spacing``) containing the box plus margin."""
    extent = float(np.max(hi - lo)) + 2.0 * margin_mm
    spacing = max(float(min_spacing), extent / size)
    center = 0.5 * (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float))
    return CropGrid(center_xyz=tuple(float(c) for c in center), spacing=spacing, size=size)


def crop_box_on_image(img: sitk.Image, grid: CropGrid) -> np.ndarray:
    """Continuous index range ``(z0, z1, y0, y1, x0, x1)`` of ``img`` covered by ``grid``."""
    lo, hi = grid.physical_bounds()
    pts = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                pts.append(img.TransformPhysicalPointToContinuousIndex((float(x), float(y), float(z))))
    arr = np.asarray(pts, dtype=float)  # columns: x, y, z index
    mn, mx = arr.min(axis=0), arr.max(axis=0)
    return np.array([mn[2], mx[2], mn[1], mx[1], mn[0], mx[0]], dtype=float)


def antialias_sigma(image_spacing: Sequence[float], crop_spacing: float) -> np.ndarray:
    """Per-axis Gaussian sigma (mm) that band-limits an image before resampling to ``crop_spacing``."""
    sp = np.asarray(image_spacing, dtype=float)
    return 0.5 * np.sqrt(np.clip(crop_spacing ** 2 - sp ** 2, 0.0, None))


def resample_to_grid(img: sitk.Image, grid: CropGrid, interpolator: int, default: float,
                     antialias: bool = True) -> np.ndarray:
    """Resample ``img`` onto ``grid``; returns a ``(z, y, x)`` array.

    Only the part of ``img`` around the crop is processed: the region of interest is
    extracted (with a margin for the smoothing and interpolation kernels), optionally
    smoothed with an anti-aliasing Gaussian, and resampled with an identity transform.
    """
    ref = grid.reference()
    sigma = antialias_sigma(img.GetSpacing(), grid.spacing) if antialias else np.zeros(3)
    box = crop_box_on_image(img, grid)
    pad = np.ceil(3.0 * sigma / np.asarray(img.GetSpacing(), dtype=float)).astype(int) + 3  # x, y, z
    size = np.asarray(img.GetSize())
    lo = np.array([math.floor(box[4]), math.floor(box[2]), math.floor(box[0])]) - pad
    hi = np.array([math.ceil(box[5]), math.ceil(box[3]), math.ceil(box[1])]) + pad
    lo = np.clip(lo, 0, size - 1)
    hi = np.clip(hi, 0, size - 1)
    pixel = img.GetPixelID()
    if np.any(hi < lo) or np.any(np.asarray(box[[1, 3, 5]]) < -0.5) or np.any(
            np.asarray(box[[0, 2, 4]]) > size[::-1] - 0.5):
        return np.full((grid.size,) * 3, default, dtype=np.float32)
    roi = sitk.RegionOfInterest(img, [int(v) for v in (hi - lo + 1)], [int(v) for v in lo])
    if np.any(sigma > 0):
        sigma_vox = sigma / np.asarray(img.GetSpacing(), dtype=float)  # x, y, z
        arr = ndimage.gaussian_filter(sitk.GetArrayFromImage(roi).astype(np.float32),
                                      sigma=tuple(float(s) for s in sigma_vox[::-1]), mode="nearest")
        smoothed = sitk.GetImageFromArray(arr)
        smoothed.CopyInformation(roi)
        roi = smoothed
        pixel = sitk.sitkFloat32
    out = sitk.Resample(roi, ref, sitk.Transform(), interpolator, float(default), pixel)
    return sitk.GetArrayFromImage(out)


def resample_labels(img: sitk.Image, grid: CropGrid) -> np.ndarray:
    """Nearest-neighbour resampling of a label/mask image onto ``grid``."""
    return resample_to_grid(img, grid, sitk.sitkNearestNeighbor, 0.0, antialias=False)


# --------------------------------------------------------------------------- inputs
@dataclass
class VisitData:
    """PET, CT and masks of one visit on the stored PET grid."""

    patient_id: str
    visit: str
    pet_img: sitk.Image
    suv: np.ndarray
    ct_img: sitk.Image | None
    ct_on_pet: np.ndarray | None
    ct_source: str
    masks: dict[str, np.ndarray]
    lesion_labels: np.ndarray
    lesion_img: sitk.Image
    segmentation: dict[str, Any]

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        sp = self.pet_img.GetSpacing()
        return (sp[2], sp[1], sp[0])

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.pet_img.GetSpacing())) / 1000.0

    def mask_image(self, name: str) -> sitk.Image:
        img = sitk.GetImageFromArray(self.masks[name].astype(np.uint8))
        img.CopyInformation(self.pet_img)
        return img


def visit_input_files(paths: Paths, patient_id: str, visit: str) -> dict[str, Path]:
    nd = paths.nifti / patient_id / visit
    md = paths.masks / patient_id / visit
    files = {
        "pet": nd / "pet_suv.nii.gz", "ct": nd / "ct.nii.gz", "ct_on_pet": nd / "ct_on_pet.nii.gz",
        "segmentation": md / "segmentation.json", "lesions": md / "lesions.nii.gz",
        "lesion_union": md / "lesion_union.nii.gz", "heart_pet": md / "heart_pet.nii.gz",
    }
    for organ in ("lung_left", "lung_right", "heart", "mediastinum", "body"):
        files[organ] = md / f"{organ}.nii.gz"
    return files


def input_fingerprint(files: Mapping[str, Path]) -> dict[str, Any]:
    """Size and modification time of every existing input file."""
    out: dict[str, Any] = {}
    for key, p in sorted(files.items()):
        try:
            st = p.stat()
            out[key] = [st.st_size, st.st_mtime_ns]
        except FileNotFoundError:
            out[key] = None
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _mask_array(path: Path, ref: sitk.Image, dtype: Any = np.uint8) -> np.ndarray:
    img = sitk.ReadImage(str(path))
    if (img.GetSize() != ref.GetSize() or not np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3)
            or not np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-2)):
        img = sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, img.GetPixelID())
    return sitk.GetArrayFromImage(img).astype(dtype)


def load_visit(files: Mapping[str, Path], patient_id: str, visit: str) -> VisitData:
    """Read the PET, CT and every mask of one visit."""
    pet_img = sitk.ReadImage(str(files["pet"]), sitk.sitkFloat32)
    suv = np.clip(np.nan_to_num(sitk.GetArrayFromImage(pet_img).astype(np.float32), nan=0.0), 0.0, None)
    seg = _read_json(files["segmentation"]) or {}
    ct_img: sitk.Image | None = None
    ct_source = "none"
    ct_on_pet: np.ndarray | None = None
    if files["ct_on_pet"].exists():
        ct_on_pet = _mask_array(files["ct_on_pet"], pet_img, np.float32)
    if files["ct"].exists() and ct_on_pet is not None:
        ct_img = sitk.ReadImage(str(files["ct"]), sitk.sitkFloat32)
        ct_source = "native"
    elif ct_on_pet is not None:
        ct_img = sitk.GetImageFromArray(ct_on_pet)
        ct_img.CopyInformation(pet_img)
        ct_source = "pet_grid"
    masks: dict[str, np.ndarray] = {}
    for organ in ("lung_left", "lung_right", "heart", "mediastinum", "body", "heart_pet", "lesion_union"):
        p = files[organ]
        masks[organ] = _mask_array(p, pet_img) > 0 if p.exists() else np.zeros(suv.shape, dtype=bool)
    if files["lesions"].exists():
        labels = _mask_array(files["lesions"], pet_img, np.int32)
    else:
        labels = np.zeros(suv.shape, dtype=np.int32)
    if not masks["lesion_union"].any() and labels.any():
        masks["lesion_union"] = labels > 0
    lesion_img = sitk.GetImageFromArray(labels.astype(np.int32))
    lesion_img.CopyInformation(pet_img)
    return VisitData(patient_id=patient_id, visit=visit, pet_img=pet_img, suv=suv, ct_img=ct_img,
                     ct_on_pet=ct_on_pet, ct_source=ct_source, masks=masks, lesion_labels=labels,
                     lesion_img=lesion_img, segmentation=seg)


# --------------------------------------------------------------------------- laterality
#: Rule names recorded as ``ipsi_rule`` (crop manifests, crop index and organ-context table).
IPSI_RULES = ("pre_primary", "post_primary", "convention_right")


def primary_lesion_side(seg: Mapping[str, Any] | None) -> str | None:
    """Lung side (``left``/``right``) of a visit's primary lesion, or ``None``.

    The primary lesion is the lesion instance with the largest total lesion glycolysis; its
    side is ``patient_level.primary_side`` of the visit's ``segmentation.json``. Records
    without that field derive it from the lesion list in the same way. A primary lesion that
    is ``midline`` (or a visit without lesions) has no side.
    """
    if not seg:
        return None
    pl = seg.get("patient_level") or {}
    if "primary_side" in pl:
        side = str(pl.get("primary_side") or "").lower()
    else:
        lesions = seg.get("lesions") or []
        primary = max(lesions, key=lambda r: float(r.get("tlg") or 0.0), default=None)
        side = str((primary or {}).get("laterality") or "").lower()
    return side if side in LATERAL_SIDES else None


def ipsilateral_side(pre_seg: Mapping[str, Any] | None,
                     post_seg: Mapping[str, Any] | None) -> tuple[str, str]:
    """``(side, rule)`` of the lung ipsilateral to the tumour, fixed for both visits.

    This is the single laterality rule of the project, shared by the lung crops and the
    organ-context features:

    1. ``pre_primary``: the side of the pretreatment primary lesion (largest TLG,
       :func:`primary_lesion_side`);
    2. ``post_primary``: otherwise (no pretreatment visit or lesion, or a midline primary),
       the side of the post-treatment primary lesion;
    3. ``convention_right``: otherwise the right lung, flagged ``ipsi_by_convention``.
    """
    for seg, visit in ((pre_seg, "pre"), (post_seg, "post")):
        side = primary_lesion_side(seg)
        if side is not None:
            return side, f"{visit}_primary"
    return "right", "convention_right"


def patient_ipsilateral_side(paths: Paths, patient_id: str) -> tuple[str, str]:
    """:func:`ipsilateral_side` from the patient's ``segmentation.json`` files."""
    segs = {v: _read_json(paths.masks / patient_id / v / "segmentation.json") for v in VISITS}
    return ipsilateral_side(segs.get("pre"), segs.get("post"))


# --------------------------------------------------------------------------- statistics
def pet_clip_value(suv: np.ndarray, body: np.ndarray, params: CropParams) -> float:
    """Upper PET clip: ``max(percentile of SUV within body, pet_clip_min)``."""
    vals = suv[body] if body.any() else suv[suv > 0]
    if vals.size == 0:
        return float(params.pet_clip_min)
    return float(max(np.percentile(vals, params.pet_clip_percentile), params.pet_clip_min))


def region_statistics(vd: VisitData, mask: np.ndarray) -> dict[str, float]:
    """Untruncated SUV / HU statistics of a region on the native PET grid."""
    n = int(mask.sum())
    out = {k: float("nan") for k in REGION_STAT_NAMES}
    out["n_voxels"] = float(n)
    out["volume_ml"] = n * vd.voxel_ml
    if n == 0:
        return out
    v = vd.suv[mask].astype(np.float64)
    out.update(suvmean=float(v.mean()), suvmax=float(v.max()), suvp95=float(np.percentile(v, 95)))
    if vd.ct_on_pet is not None:
        out["hu_mean"] = float(vd.ct_on_pet[mask].astype(np.float64).mean())
    return out


def burden_statistics(vd: VisitData) -> dict[str, float]:
    """Patient-level lesion statistics (segmentation summary values, measured on the masks otherwise)."""
    pl = vd.segmentation.get("patient_level") or {}
    lesions = vd.segmentation.get("lesions") or []
    union = vd.masks["lesion_union"]
    n_les = len(lesions) if lesions else int(len(np.unique(vd.lesion_labels[vd.lesion_labels > 0])))
    out = {"lesion_count": float(n_les)}
    if n_les == 0 or not union.any():
        out.update(mtv_ml=0.0, suvmax=0.0, suvpeak=0.0, suvmean=0.0, tlg=0.0)
        return out
    v = vd.suv[union].astype(np.float64)
    mtv = float(union.sum()) * vd.voxel_ml
    measured = {"mtv_ml": mtv, "suvmax": float(v.max()), "suvpeak": float("nan"),
                "suvmean": float(v.mean()), "tlg": mtv * float(v.mean())}
    for key, value in measured.items():
        stored = pl.get(key)
        out[key] = float(stored) if stored is not None else value
    return out


# --------------------------------------------------------------------------- crop builders
def _ct_window(arr: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return np.clip(arr, window[0], window[1]).astype(np.float32)


def _sample_images(vd: VisitData, grid: CropGrid, clip: float, params: CropParams,
                   lung: bool) -> dict[str, np.ndarray]:
    pet = resample_to_grid(vd.pet_img, grid, sitk.sitkLinear, 0.0)
    out = {"pet": np.clip(pet, 0.0, clip).astype(np.float32)}
    if vd.ct_img is not None:
        ct = resample_to_grid(vd.ct_img, grid, sitk.sitkBSpline, HU_FILL_PET_GRID)
        out["ct"] = _ct_window(ct, params.ct_window)
        if lung:
            out["ct_lung"] = _ct_window(ct, params.ct_lung_window)
    else:
        out["ct"] = np.full(pet.shape, params.ct_window[0], dtype=np.float32)
        if lung:
            out["ct_lung"] = np.full(pet.shape, params.ct_lung_window[0], dtype=np.float32)
    return out


def _common(vd: VisitData, region: str, observed: bool, clip: float, flags: Iterable[str]) -> dict[str, Any]:
    return {
        "observed": np.array(bool(observed)),
        "ct_available": np.array(vd.ct_img is not None),
        "pet_clip_suv": np.array(float(clip)),
        "region": np.array(region),
        "visit": np.array(vd.visit),
        "patient_id": np.array(vd.patient_id),
        "flags": np.array(sorted(set(flags)), dtype=str),
        "crops_version": np.array(CROPS_VERSION),
    }


def _empty_region(vd: VisitData, region: str, size: int, clip: float, params: CropParams,
                  flags: Iterable[str], stats: Mapping[str, float] | None = None) -> dict[str, Any]:
    shape = (size,) * 3
    arrays: dict[str, Any] = {
        "pet": np.zeros(shape, np.float32),
        "ct": np.full(shape, params.ct_window[0], np.float32),
        "mask": np.zeros(shape, np.uint8),
        "spacing": np.full(3, float(params.min_spacing_mm)),
        "origin": np.zeros(3),
        "bbox": np.zeros(6, dtype=np.int64),
        "crop_box_pet": np.zeros(6),
    }
    if region in LUNG_REGIONS:
        arrays["ct_lung"] = np.full(shape, params.ct_lung_window[0], np.float32)
    stats = dict(stats or {})
    arrays["region_stat_names"] = np.array(list(stats), dtype=str)
    arrays["region_stats"] = np.array(list(stats.values()), dtype=np.float64)
    arrays.update(_common(vd, region, False, clip, flags))
    return arrays


def region_crop(vd: VisitData, region: str, mask: np.ndarray, clip: float, params: CropParams,
                flags: Iterable[str] = (), box_mask: np.ndarray | None = None,
                margin_mm: float | None = None, extra_masks: Mapping[str, np.ndarray] | None = None,
                extra_stats: Mapping[str, float] | None = None) -> dict[str, Any]:
    """64^3 crop of one region mask (``box_mask`` widens the field of view when given)."""
    size = params.organ_size
    stats = region_statistics(vd, mask)
    if extra_stats:
        stats.update({f"burden_{k}": v for k, v in extra_stats.items()})
    bbox = mask_bbox(mask)
    if bbox is None:
        return _empty_region(vd, region, size, clip, params, [*flags, "empty_mask"], stats)
    fov = mask | box_mask if box_mask is not None else mask
    lo, hi = bbox_physical(vd.pet_img, mask_bbox(fov))  # type: ignore[arg-type]
    grid = fit_grid(lo, hi, size, params.min_spacing_mm,
                    params.organ_margin_mm if margin_mm is None else margin_mm)
    arrays: dict[str, Any] = _sample_images(vd, grid, clip, params, lung=region in LUNG_REGIONS)
    mask_img = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_img.CopyInformation(vd.pet_img)
    arrays["mask"] = (resample_labels(mask_img, grid) > 0).astype(np.uint8)
    for key, m in (extra_masks or {}).items():
        mi = sitk.GetImageFromArray(m.astype(np.uint8))
        mi.CopyInformation(vd.pet_img)
        arrays[key] = (resample_labels(mi, grid) > 0).astype(np.uint8)
    observed = bool(arrays["mask"].any())
    arrays.update(
        spacing=np.full(3, grid.spacing), origin=grid.origin_xyz[::-1].copy(),
        bbox=np.asarray(bbox, dtype=np.int64), crop_box_pet=crop_box_on_image(vd.pet_img, grid),
        region_stat_names=np.array(list(stats), dtype=str),
        region_stats=np.array(list(stats.values()), dtype=np.float64),
    )
    arrays.update(_common(vd, region, observed, clip, [*flags] + ([] if observed else ["empty_crop_mask"])))
    return arrays


def lesion_crops(vd: VisitData, clip: float, params: CropParams, flags: Iterable[str] = ()) -> dict[str, Any]:
    """Stacked per-instance lesion crops (observed with zero instances when no lesion exists)."""
    size = params.lesion_size
    records = {int(r["label"]): r for r in vd.segmentation.get("lesions") or [] if "label" in r}
    labels = [int(v) for v in np.unique(vd.lesion_labels) if v > 0]
    per: dict[str, list[Any]] = {k: [] for k in (
        "pet", "ct", "mask", "label", "suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg", "hu_mean", "n_voxels",
        "laterality", "compartment", "fov_scaled", "instance_spacing", "instance_origin", "instance_bbox")}
    nominal_extent = size * params.min_spacing_mm
    for lab in labels:
        m = vd.lesion_labels == lab
        bbox = mask_bbox(m)
        assert bbox is not None
        lo, hi = bbox_physical(vd.pet_img, bbox)
        grid = fit_grid(lo, hi, size, params.min_spacing_mm, params.lesion_margin_mm)
        imgs = _sample_images(vd, grid, clip, params, lung=False)
        lab_crop = resample_labels(vd.lesion_img, grid)
        rec = records.get(lab, {})
        v = vd.suv[m].astype(np.float64)
        vol = float(m.sum()) * vd.voxel_ml
        mean = float(v.mean())
        per["pet"].append(imgs["pet"])
        per["ct"].append(imgs["ct"])
        per["mask"].append((lab_crop == lab).astype(np.uint8))
        per["label"].append(lab)
        per["suvmax"].append(float(rec.get("suvmax", v.max())))
        per["suvpeak"].append(float(rec["suvpeak"]) if rec.get("suvpeak") is not None else float("nan"))
        per["suvmean"].append(float(rec.get("suvmean", mean)))
        per["mtv_ml"].append(float(rec.get("volume_ml", vol)))
        per["tlg"].append(float(rec.get("tlg", vol * mean)))
        hu = rec.get("ct_mean_hu")
        if hu is None and vd.ct_on_pet is not None:
            hu = float(vd.ct_on_pet[m].mean())
        per["hu_mean"].append(float(hu) if hu is not None else float("nan"))
        per["n_voxels"].append(int(m.sum()))
        per["laterality"].append(str(rec.get("laterality", "")))
        per["compartment"].append(str(rec.get("compartment", "")))
        per["fov_scaled"].append(grid.spacing > params.min_spacing_mm + 1e-9)
        per["instance_spacing"].append(np.full(3, grid.spacing))
        per["instance_origin"].append(grid.origin_xyz[::-1].copy())
        per["instance_bbox"].append(np.asarray(bbox, dtype=np.int64))
    n = len(labels)
    shape = (n, size, size, size)
    arrays: dict[str, Any] = {
        "pet": np.stack(per["pet"]).astype(np.float32) if n else np.zeros(shape, np.float32),
        "ct": np.stack(per["ct"]).astype(np.float32) if n else np.zeros(shape, np.float32),
        "mask": np.stack(per["mask"]).astype(np.uint8) if n else np.zeros(shape, np.uint8),
        "label": np.asarray(per["label"], dtype=np.int32),
        "n_voxels": np.asarray(per["n_voxels"], dtype=np.int64),
        "laterality": np.asarray(per["laterality"], dtype=str),
        "compartment": np.asarray(per["compartment"], dtype=str),
        "fov_scaled": np.asarray(per["fov_scaled"], dtype=bool),
        "instance_spacing": np.asarray(per["instance_spacing"], dtype=np.float64).reshape(n, 3),
        "instance_origin": np.asarray(per["instance_origin"], dtype=np.float64).reshape(n, 3),
        "instance_bbox": np.asarray(per["instance_bbox"], dtype=np.int64).reshape(n, 6),
        "spacing": np.full(3, float(params.min_spacing_mm)),
        "origin": np.zeros(3),
        "bbox": np.asarray(mask_bbox(vd.lesion_labels > 0) or (0,) * 6, dtype=np.int64),
        "crop_box_pet": np.zeros(6),
        "nominal_extent_mm": np.array(nominal_extent),
    }
    for k in ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg", "hu_mean"):
        arrays[k] = np.asarray(per[k], dtype=np.float64)
    stats = burden_statistics(vd)
    arrays["region_stat_names"] = np.array(list(stats), dtype=str)
    arrays["region_stats"] = np.array(list(stats.values()), dtype=np.float64)
    fl = list(flags) + (["no_lesion"] if n == 0 else []) + (["lesion_fov_scaled"] if any(per["fov_scaled"]) else [])
    arrays.update(_common(vd, "lesion", True, clip, fl))
    return arrays


def thorax_mask(vd: VisitData, params: CropParams) -> np.ndarray:
    """Body voxels within the axial slab spanned by the thoracic organs plus a margin."""
    organs = vd.masks["lung_left"] | vd.masks["lung_right"] | vd.masks["heart"] | vd.masks["mediastinum"]
    body = vd.masks["body"]
    if not organs.any():
        return np.zeros_like(body)
    zs = np.flatnonzero(organs.any(axis=(1, 2)))
    dz = vd.spacing_zyx[0]
    m = int(math.ceil(params.thorax_slab_margin_mm / dz))
    z0, z1 = max(0, zs[0] - m), min(body.shape[0], zs[-1] + 1 + m)
    out = np.zeros_like(body)
    out[z0:z1] = body[z0:z1] if body.any() else True
    return out


def build_visit_crops(vd: VisitData, ipsi_side: str, ipsi_rule: str,
                      params: CropParams) -> dict[str, dict[str, Any]]:
    """All region crops of one visit as ``{region: arrays}``."""
    clip = pet_clip_value(vd.suv, vd.masks["body"], params)
    flags: list[str] = []
    if vd.ct_img is None:
        flags.append("no_ct")
    if ipsi_rule == "convention_right":
        flags.append("ipsi_by_convention")
    contra_side = "left" if ipsi_side == "right" else "right"
    out: dict[str, dict[str, Any]] = {}
    out["lesion"] = lesion_crops(vd, clip, params, flags)
    burden = burden_statistics(vd)
    union = vd.masks["lesion_union"]
    if union.any():
        out["tumour_burden"] = region_crop(vd, "tumour_burden", union, clip, params, flags, extra_stats=burden)
    else:
        stats = {**region_statistics(vd, union), **{f"burden_{k}": v for k, v in burden.items()}}
        out["tumour_burden"] = _empty_region(vd, "tumour_burden", params.organ_size, clip, params,
                                             [*flags, "no_lesion"], stats)
    side_flags = [*flags, f"ipsi_{ipsi_side}", f"ipsi_rule_{ipsi_rule}"]
    out["lung_ipsi"] = region_crop(vd, "lung_ipsi", vd.masks[f"lung_{ipsi_side}"], clip, params, side_flags)
    out["lung_contra"] = region_crop(vd, "lung_contra", vd.masks[f"lung_{contra_side}"], clip, params, side_flags)
    heart_pet = vd.masks["heart_pet"]
    out["heart"] = region_crop(vd, "heart", vd.masks["heart"], clip, params, flags,
                               box_mask=heart_pet if heart_pet.any() else None,
                               extra_masks={"mask_pet": heart_pet} if heart_pet.any() else None)
    out["mediastinum"] = region_crop(vd, "mediastinum", vd.masks["mediastinum"], clip, params, flags)
    out["thorax"] = region_crop(vd, "thorax", thorax_mask(vd, params), clip, params, flags)
    for arrays in out.values():
        arrays["ipsi_side"] = np.array(ipsi_side)
    missing = set(REGIONS) - set(out)
    if missing:
        raise RuntimeError(f"regions without a crop builder: {sorted(missing)}")
    return out


# --------------------------------------------------------------------------- writing
def save_npz_atomic(path: Path, arrays: Mapping[str, Any]) -> None:
    """Write a compressed ``.npz`` via a temporary file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, path)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    raise TypeError(f"not JSON serialisable: {type(v)}")


def region_summary(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Compact manifest entry of one region crop."""
    mask = np.asarray(arrays["mask"])
    names = [str(s) for s in np.asarray(arrays["region_stat_names"]).reshape(-1)]
    vals = np.asarray(arrays["region_stats"], dtype=float).reshape(-1)
    stats = {n: (float(v) if math.isfinite(v) else None) for n, v in zip(names, vals)}
    entry: dict[str, Any] = {
        "observed": bool(np.asarray(arrays["observed"])),
        "shape": list(mask.shape),
        "spacing_mm": float(np.asarray(arrays["spacing"]).reshape(-1)[0]),
        "mask_voxels": int(mask.astype(bool).sum()),
        "flags": [str(s) for s in np.asarray(arrays["flags"]).reshape(-1)],
        "stats": stats,
    }
    if mask.ndim == 4:
        entry["n_instances"] = int(mask.shape[0])
        entry["n_fov_scaled"] = int(np.asarray(arrays["fov_scaled"]).sum())
    return entry


# --------------------------------------------------------------------------- jobs
@dataclass(frozen=True)
class CropJob:
    patient_id: str
    visit: str
    ipsi_side: str
    ipsi_rule: str


def crop_dir(paths: Paths, patient_id: str, visit: str) -> Path:
    return paths.crops / patient_id / visit


def visit_is_current(paths: Paths, job: CropJob, params: CropParams) -> bool:
    out = crop_dir(paths, job.patient_id, job.visit)
    man = _read_json(out / MANIFEST)
    if not man or man.get("status") != "ok" or man.get("crops_version") != CROPS_VERSION:
        return False
    if (man.get("params_digest") != params.digest() or man.get("ipsi_side") != job.ipsi_side
            or man.get("ipsi_rule") != job.ipsi_rule):
        return False
    if man.get("inputs") != input_fingerprint(visit_input_files(paths, job.patient_id, job.visit)):
        return False
    return all((out / f"{r}.npz").exists() for r in REGIONS)


def process_visit(paths: Paths, job: CropJob, params: CropParams) -> dict[str, Any]:
    """Build, write and summarise all crops of one visit."""
    t0 = time.time()
    files = visit_input_files(paths, job.patient_id, job.visit)
    fingerprint = input_fingerprint(files)
    vd = load_visit(files, job.patient_id, job.visit)
    crops = build_visit_crops(vd, job.ipsi_side, job.ipsi_rule, params)
    out = crop_dir(paths, job.patient_id, job.visit)
    for region in REGIONS:
        save_npz_atomic(out / f"{region}.npz", crops[region])
    manifest = {
        "patient_id": job.patient_id, "visit": job.visit, "status": "ok",
        "crops_version": CROPS_VERSION, "params": asdict(params), "params_digest": params.digest(),
        "ipsi_side": job.ipsi_side, "ipsi_rule": job.ipsi_rule, "ct_source": vd.ct_source,
        "pet_clip_suv": float(np.asarray(crops["lesion"]["pet_clip_suv"])),
        "organ_source": vd.segmentation.get("organ_source"),
        "regions": {r: region_summary(crops[r]) for r in REGIONS},
        "inputs": fingerprint, "created": time.time(), "seconds": round(time.time() - t0, 2),
    }
    _write_json_atomic(out / MANIFEST, manifest)
    return manifest


def _worker_init(threads: int) -> None:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(max(1, threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, threads)))


def _run_job(args: tuple[Paths, CropJob, CropParams]) -> dict[str, Any]:
    paths, job, params = args
    try:
        man = process_visit(paths, job, params)
        return {"patient_id": job.patient_id, "visit": job.visit, "status": "ok", "seconds": man["seconds"]}
    except Exception as exc:  # noqa: BLE001 - reported per visit, the run continues
        log.exception("%s %s: crop extraction failed", job.patient_id, job.visit)
        out = crop_dir(paths, job.patient_id, job.visit)
        out.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(out / MANIFEST, {"patient_id": job.patient_id, "visit": job.visit, "status": "failed",
                                            "crops_version": CROPS_VERSION, "error": repr(exc),
                                            "created": time.time()})
        return {"patient_id": job.patient_id, "visit": job.visit, "status": "failed", "error": repr(exc)}


def segmented_visits(paths: Paths, patients: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """``(patient_id, visit)`` pairs with a successful segmentation and a PET volume."""
    wanted = {normalize_patient_id(p) for p in patients} if patients else None
    out: list[tuple[str, str]] = []
    if not paths.masks.is_dir():
        return out
    for pdir in sorted(paths.masks.iterdir()):
        if not pdir.is_dir() or (wanted is not None and pdir.name not in wanted):
            continue
        for visit in VISITS:
            seg = _read_json(pdir / visit / "segmentation.json")
            if seg and seg.get("status") == "ok" and (paths.nifti / pdir.name / visit / "pet_suv.nii.gz").exists():
                out.append((pdir.name, visit))
    return out


def plan_jobs(paths: Paths, patients: Sequence[str] | None = None) -> list[CropJob]:
    """One job per segmented visit with the patient-level ipsilateral side resolved."""
    visits = segmented_visits(paths, patients)
    by_patient: dict[str, list[str]] = {}
    for pid, visit in visits:
        by_patient.setdefault(pid, []).append(visit)
    jobs: list[CropJob] = []
    for pid, vs in sorted(by_patient.items()):
        side, rule = patient_ipsilateral_side(paths, pid)
        jobs.extend(CropJob(pid, v, side, rule) for v in sorted(vs, key=VISITS.index))
    return jobs


def build_index(paths: Paths) -> pd.DataFrame:
    """Visit-region table assembled from every crop manifest."""
    rows: list[dict[str, Any]] = []
    if paths.crops.is_dir():
        for man_path in sorted(paths.crops.glob(f"*/*/{MANIFEST}")):
            man = _read_json(man_path)
            if not man:
                continue
            base = {"patient_id": man.get("patient_id"), "visit": man.get("visit"),
                    "status": man.get("status"), "ipsi_side": man.get("ipsi_side"),
                    "ipsi_rule": man.get("ipsi_rule"), "ct_source": man.get("ct_source"),
                    "organ_source": man.get("organ_source"), "pet_clip_suv": man.get("pet_clip_suv")}
            regions = man.get("regions") or {}
            if not regions:
                rows.append({**base, "region": None})
            for region, entry in regions.items():
                stats = entry.get("stats") or {}
                rows.append({**base, "region": region, "observed": entry.get("observed"),
                             "spacing_mm": entry.get("spacing_mm"), "mask_voxels": entry.get("mask_voxels"),
                             "n_instances": entry.get("n_instances"), "n_fov_scaled": entry.get("n_fov_scaled"),
                             "volume_ml": stats.get("volume_ml", stats.get("mtv_ml")),
                             "flags": ";".join(entry.get("flags") or [])})
    df = pd.DataFrame(rows)
    out = paths.derived / "crops_index.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return df


def summarise(index: pd.DataFrame) -> dict[str, Any]:
    """Counts reported through the status file and the CLI."""
    if index.empty or "region" not in index:
        return {}
    ok = index[index["status"] == "ok"]
    vis = ok.drop_duplicates(["patient_id", "visit"])
    out: dict[str, Any] = {
        "visits_ok": int(len(vis)),
        "visits_failed": int(index[index["status"] == "failed"].drop_duplicates(["patient_id", "visit"]).shape[0]),
        "patients": int(vis["patient_id"].nunique()),
        "visits_by_visit": {k: int(v) for k, v in vis["visit"].value_counts().items()},
        "ipsi_rule": {k: int(v) for k, v in vis.drop_duplicates("patient_id")["ipsi_rule"].value_counts().items()},
        "ct_source": {k: int(v) for k, v in vis["ct_source"].value_counts().items()},
    }
    obs = ok.groupby(["region", "visit"])["observed"].agg(lambda s: int(pd.Series(s).astype(bool).sum()))
    out["observed"] = {f"{r}.{v}": int(n) for (r, v), n in obs.items()}
    les = ok[ok["region"] == "lesion"]
    out["lesion_instances"] = int(les["n_instances"].fillna(0).sum())
    out["lesion_fov_scaled"] = int(les["n_fov_scaled"].fillna(0).sum())
    out["post_zero_lesion"] = int(((les["visit"] == "post") & (les["n_instances"] == 0)).sum())
    return out


def run(paths: Paths, patients: Sequence[str] | None = None, workers: int = 2, force: bool = False,
        params: CropParams | None = None, threads_per_worker: int = 2) -> dict[str, Any]:
    """Extract crops for every segmented visit (skipping current ones unless ``force``)."""
    params = params or CropParams()
    jobs = plan_jobs(paths, patients)
    todo = [j for j in jobs if force or not visit_is_current(paths, j, params)]
    log.info("%d segmented visits, %d to process", len(jobs), len(todo))
    status = StatusWriter("crops", total=len(jobs), directory=paths.status)
    status.set(done=len(jobs) - len(todo), message=f"{len(todo)} visits to process")
    failures: list[dict[str, Any]] = []
    try:
        if todo:
            n_proc = max(1, min(workers, len(todo)))
            args = [(paths, j, params) for j in todo]
            if n_proc == 1:
                _worker_init(threads_per_worker)
                results: Iterable[dict[str, Any]] = map(_run_job, args)
                for res in results:
                    if res["status"] != "ok":
                        failures.append(res)
                    status.step(message=f"{res['patient_id']} {res['visit']}", failed=len(failures))
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(n_proc, initializer=_worker_init, initargs=(threads_per_worker,)) as pool:
                    for res in pool.imap_unordered(_run_job, args, chunksize=1):
                        if res["status"] != "ok":
                            failures.append(res)
                        status.step(message=f"{res['patient_id']} {res['visit']}", failed=len(failures))
        index = build_index(paths)
        summary = summarise(index)
        summary["processed"] = len(todo)
        summary["failures"] = failures
        status.set(extra=summary)
        status.finish("done" if not failures else "failed",
                      message=f"{summary.get('visits_ok', 0)} visits with crops, {len(failures)} failed")
        return summary
    except BaseException as exc:
        status.fail(f"crop extraction aborted: {exc!r}")
        raise


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--patients", nargs="*", default=None, help="restrict to these patient identifiers")
    ap.add_argument("--workers", type=int, default=2, help="worker processes")
    ap.add_argument("--threads", type=int, default=2, help="SimpleITK threads per worker")
    ap.add_argument("--force", action="store_true", help="recompute crops even when current")
    ap.add_argument("--index-only", action="store_true", help="only rebuild derived/crops_index.parquet")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    paths = get_paths()
    if args.index_only:
        summary = summarise(build_index(paths))
    else:
        summary = run(paths, args.patients, workers=args.workers, force=args.force,
                      threads_per_worker=args.threads)
    print(json.dumps(summary, indent=1, default=_json_default))
    return 0 if not summary.get("failures") else 1


if __name__ == "__main__":
    sys.exit(main())
