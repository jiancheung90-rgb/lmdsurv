"""DICOM series audit, visit assignment and PET/CT pairing.

Every downloaded PT and CT series is audited from its DICOM headers (one record
per series, written to ``series_audit.parquet``).  PET studies are then
grouped into imaging days per patient, the pretreatment (``pre``) and
post-treatment (``post``) visits are identified, and for each visit the
attenuation-corrected whole-body PET reconstruction and the hybrid CT used for
attenuation correction are selected (``visits.parquet``; one row per patient
and visit).

Visit identification uses the per-study ``Longitudinal Temporal Offset From
Event`` of the TCIA manifest (days from the baseline event).  When the PET
technical case-report form (``TA``) is available, its protocol time point
(baseline / post-treatment) and imaging day anchor the assignment after
estimating the constant day offset between the form base date and the
manifest baseline; otherwise the earliest PET day is ``pre`` and the first PET
day 60-300 days later is ``post``.

The command line is incremental: series already audited are not re-read, and
visits whose CT series are still downloading are marked as not ready.

Usage::

    python -m lmdsurv.data.dicom_audit --workers 2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pydicom

from ..config import Paths, case_from_patient_id, get_paths
from ..status import StatusWriter
from . import worker_context
from . import suv as suvmod

log = logging.getLogger("lmdsurv.data.dicom_audit")

# Malformed numeric strings in vendor headers (e.g. IS '120000.') are parsed leniently.
warnings.filterwarnings("ignore", category=UserWarning, module=r"pydicom\..*")

AUDIT_VERSION = 6

PET_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.128",      # PET Image Storage
    "1.2.840.10008.5.1.4.1.1.130",      # Enhanced PET
    "1.2.840.10008.5.1.4.1.1.128.1",    # Legacy converted enhanced PET
}
CT_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.2",        # CT Image Storage
    "1.2.840.10008.5.1.4.1.1.2.1",      # Enhanced CT
    "1.2.840.10008.5.1.4.1.1.2.2",      # Legacy converted enhanced CT
}

MIN_VOLUME_SLICES = 20
CT_MIN_COVERAGE = 0.5          # fraction of the PET axial extent a candidate CT must cover
CT_FULL_COVERAGE = 0.9
FORM_DAY_TOLERANCE = 3         # days between manifest offset and form imaging day
POST_GAP_RANGE_DAYS = (60, 300)  # heuristic pre -> post interval window
DOWNLOAD_FINISHED_STATES = {"complete", "complete_with_failures", "done", "finished"}

# ----------------------------------------------------------------- description rules
_NAC_RE = re.compile(
    r"(no[\s_\-]*ac\b|non[\s_\-]*ac|no[\s_\-]*attn|noattn|uncorr|without[\s_\-]*ac|"
    r"(?<![a-z])nac(?![a-z])|wb_?nac)", re.I)
_PET_REFORMAT_RE = re.compile(
    r"(\bmip\b|\[mip|coronal|sagittal|tomo\b|render|screen|capture|fusion|report)", re.I)
_DELAY_RE = re.compile(r"delay", re.I)
_PARTIAL_BODY_RE = re.compile(r"(\blegs?\b|lower[\s_]*ext|extremit|\bbrain\b|\bfeet\b|\bfoot\b)", re.I)
_TRANSFORMED_RE = re.compile(r"(_tr\b|_tr\.|transformed|resamp|registered)", re.I)
_PET_AC_HINT_RE = re.compile(r"(\bac\b|ctac|wbac|attn|atten|corrected|_ac\b|ac[\s_]|osem|ramla)", re.I)

_CT_LOCALIZER_RE = re.compile(
    r"(scout|topogram|surview|localizer|localiser|smart[\s_]*prep|bolus|monitor|\btest\b|dose\s*report)", re.I)
_CT_REFORMAT_RE = re.compile(r"(coronal|sagittal|\bmpr\b|reformat|\bmip\b|\b3d\b|volume\s*render)", re.I)
_CT_AC_HINT_RE = re.compile(
    r"(atten|ctac|\bac\b|ct[\s_]*wb|wb[\s_]*ct|\bwb\b|pet|low[\s_\-]*dose|ldct|ct\s*images|whole[\s_\-]*body|"
    r"ct\s*slices|abd\.ct)", re.I)
_CT_CONTRAST_DESC_RE = re.compile(
    r"(contrast|\+c\b|w/\s*con|with\s*con|arterial|venous|portal|\bpe\b|angio|\bcta\b|post\s*con)", re.I)
_CT_SHARP_KERNEL_RE = re.compile(r"(lung|bone|b[5-9]\d|\bhr\b|high|detail|sharp|edge|fc5\d|fc8\d|yc|yd|ye)", re.I)
_CT_SHARP_DESC_RE = re.compile(r"(lung|hrct|hi[\s\-]*res|high\s*res|bone|\bhr\b|inspiration|expiration)", re.I)
_CONTRAST_NONE_RE = re.compile(r"^(none|no|n/a|na|0|-+)?$", re.I)


# ----------------------------------------------------------------- small helpers
def _s(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("ascii", errors="ignore")
    return str(value).strip().strip("\x00").strip()


def _f(value: Any) -> float | None:
    return suvmod._to_float(value)  # noqa: SLF001 - shared numeric parser


def _num(value: Any, default: float = 0.0) -> float:
    """Float value with ``default`` for missing or NaN entries."""
    v = _f(value)
    return default if v is None else v


def _join(items: Iterable[str]) -> str:
    return ";".join(dict.fromkeys(i for i in items if i))


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def parse_offset(value: Any) -> float | None:
    """Parse a manifest day offset such as ``'-7.0`` or ``23.0``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lstrip("'").strip()
    try:
        return float(s)
    except ValueError:
        return None


# ----------------------------------------------------------------- inputs
def load_series_index(path: Path, modalities: Sequence[str] = ("PT", "CT")) -> pd.DataFrame:
    """NBIA series index restricted to the given modalities."""
    with open(path) as f:
        rows = json.load(f)
    df = pd.DataFrame(rows)
    df = df[df["Modality"].isin(modalities)].copy()
    keep = {
        "PatientID": "patient_id", "StudyInstanceUID": "study_uid", "SeriesInstanceUID": "series_uid",
        "Modality": "modality", "SeriesDescription": "index_description", "ImageCount": "index_image_count",
        "StudyDesc": "study_description", "Manufacturer": "index_manufacturer",
    }
    for k in keep:
        if k not in df.columns:
            df[k] = None
    return df[list(keep)].rename(columns=keep).reset_index(drop=True)


def load_manifest(path: Path) -> pd.DataFrame:
    """TCIA manifest digest: per-series day offsets and patient sex."""
    m = pd.read_excel(path)
    out = pd.DataFrame({
        "patient_id": m["Patient ID"].astype(str),
        "study_uid": m["Study Instance UID"].astype(str),
        "series_uid": m["Series Instance UID"].astype(str),
        "offset_days": [parse_offset(v) for v in m["Longitudinal Temporal Offset From Event"]],
        "manifest_sex": m.get("Patient Sex"),
        "manifest_study_description": m.get("Study Description"),
    })
    return out


@dataclass(frozen=True)
class FormVisit:
    """One completed PET examination recorded on the PET technical form."""

    case_number: int
    timepoint: str               # 'pre' | 'post'
    day: float                   # days from the form base date
    weight_kg: float | None
    height_cm: float | None
    dose_mbq: float | None
    injection_hhmm: float | None
    emission_start_hhmm: float | None


def _hhmm_to_min(v: float | None) -> float | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    v = int(round(float(v)))
    hh, mm = divmod(v, 100)
    if hh > 23 or mm > 59:
        return None
    return hh * 60.0 + mm


def load_form_visits(form_dirs: Sequence[Path]) -> list[FormVisit]:
    """Completed baseline / post-treatment PET examinations from the TA forms."""
    out: list[FormVisit] = []
    for d in form_dirs:
        p = Path(d) / "TA.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        cols = {c.lower(): c for c in t.columns}

        def col(name: str, cols=cols, t=t) -> pd.Series:
            c = cols.get(name.lower())
            return t[c] if c is not None else pd.Series([np.nan] * len(t))

        tp, done, day = col("tae1"), col("tae3"), col("tae7d")
        for i in range(len(t)):
            if pd.isna(tp.iloc[i]) or int(tp.iloc[i]) not in (1, 2):
                continue
            if pd.isna(done.iloc[i]) or int(done.iloc[i]) != 2 or pd.isna(day.iloc[i]):
                continue

            def num(name: str, i=i) -> float | None:
                v = col(name).iloc[i]
                return None if pd.isna(v) else float(v)

            dose_mci = num("tae18")
            out.append(FormVisit(
                case_number=int(t[cols["cn"]].iloc[i]),
                timepoint="pre" if int(tp.iloc[i]) == 1 else "post",
                day=float(day.iloc[i]),
                weight_kg=num("tae15"),
                height_cm=num("tae16"),
                dose_mbq=dose_mci * 37.0 if dose_mci is not None else None,
                injection_hhmm=num("tae20"),
                emission_start_hhmm=num("tae38"),
            ))
    return out


def load_form_not_done(form_dirs: Sequence[Path]) -> dict[int, set[str]]:
    """Baseline / post-treatment PET examinations explicitly recorded as not performed."""
    out: dict[int, set[str]] = {}
    for d in form_dirs:
        p = Path(d) / "TA.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        cols = {c.lower(): c for c in t.columns}
        if not {"cn", "tae1", "tae3"} <= set(cols):
            continue
        for cn, tp, done in zip(t[cols["cn"]], t[cols["tae1"]], t[cols["tae3"]]):
            if pd.notna(tp) and pd.notna(done) and int(done) == 1 and int(tp) in (1, 2):
                out.setdefault(int(cn), set()).add("pre" if int(tp) == 1 else "post")
    return out


def discover_complete_series(dicom_root: Path) -> dict[str, Path]:
    """Map SeriesInstanceUID -> directory for every series with a ``.complete`` marker."""
    out: dict[str, Path] = {}
    if not dicom_root.exists():
        return out
    for marker in dicom_root.glob("*/*/*/.complete"):
        out[marker.parent.name] = marker.parent
    return out


def download_finished(state_path: Path) -> bool:
    """Whether the background DICOM download has finished."""
    try:
        with open(state_path) as f:
            st = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return str(st.get("status", "")).lower() in DOWNLOAD_FINISHED_STATES


# ----------------------------------------------------------------- geometry
@dataclass
class SeriesGeometry:
    """Slice geometry of the dominant image stack in a series."""

    n_files: int
    n_slices: int
    n_duplicates: int
    n_other_geometry: int
    rows: int | None
    cols: int | None
    pixel_spacing: tuple[float, float] | None
    orientation: tuple[float, ...] | None
    is_axial: bool
    slice_spacing: float | None
    spacing_uniform: bool
    max_spacing_deviation: float | None
    gantry_tilt_deg: float | None
    z_min: float | None
    z_max: float | None


def stack_geometry(headers: Sequence[pydicom.Dataset]) -> tuple[SeriesGeometry, list[int]]:
    """Geometry of the dominant stack and the indices of its slices, sorted along the normal.

    Slices are grouped by (rows, columns, orientation, pixel spacing); the most
    frequent group is the volume.  Within it, slices are sorted by their
    position along the slice normal and duplicate positions are dropped.
    """
    keys: list[tuple | None] = []
    for h in headers:
        iop, ipp = h.get("ImageOrientationPatient"), h.get("ImagePositionPatient")
        if iop is None or ipp is None or h.get("Rows") is None:
            keys.append(None)
            continue
        ps = h.get("PixelSpacing") or (1.0, 1.0)
        keys.append((int(h.Rows), int(h.Columns), tuple(round(float(x), 3) for x in iop),
                     tuple(round(float(x), 4) for x in ps)))
    valid = [k for k in keys if k is not None]
    if not valid:
        return SeriesGeometry(len(headers), 0, 0, len(headers), None, None, None, None, False, None,
                              False, None, None, None, None), []
    dominant, _ = Counter(valid).most_common(1)[0]
    idx = [i for i, k in enumerate(keys) if k == dominant]
    iop = np.array([float(x) for x in headers[idx[0]].ImageOrientationPatient])
    row, col = iop[:3], iop[3:]
    normal = np.cross(row, col)
    nn = np.linalg.norm(normal)
    normal = normal / nn if nn > 0 else np.array([0.0, 0.0, 1.0])
    pos = np.array([[float(x) for x in headers[i].ImagePositionPatient] for i in idx])
    proj = pos @ normal
    order = np.argsort(proj, kind="stable")
    sorted_idx, sorted_proj, sorted_pos = [], [], []
    n_dup = 0
    for o in order:
        if sorted_proj and abs(proj[o] - sorted_proj[-1]) < 1e-3:
            n_dup += 1
            continue
        sorted_idx.append(idx[o])
        sorted_proj.append(proj[o])
        sorted_pos.append(pos[o])
    sp = np.diff(sorted_proj)
    slice_spacing = float(np.median(sp)) if sp.size else None
    max_dev = float(np.max(np.abs(sp - slice_spacing))) if sp.size else None
    uniform = bool(sp.size == 0 or max_dev <= 0.05 * slice_spacing + 0.01)
    tilt = None
    if len(sorted_pos) > 1:
        step = np.asarray(sorted_pos[-1]) - np.asarray(sorted_pos[0])
        sn = np.linalg.norm(step)
        if sn > 0:
            tilt = float(np.degrees(np.arccos(np.clip(abs(step @ normal) / sn, -1.0, 1.0))))
    zs = np.array([p[2] for p in sorted_pos])
    geom = SeriesGeometry(
        n_files=len(headers), n_slices=len(sorted_idx), n_duplicates=n_dup,
        n_other_geometry=len(headers) - len(idx), rows=dominant[0], cols=dominant[1],
        pixel_spacing=tuple(float(x) for x in dominant[3]), orientation=tuple(float(x) for x in dominant[2]),
        is_axial=bool(abs(normal[2]) > 0.98), slice_spacing=slice_spacing, spacing_uniform=uniform,
        max_spacing_deviation=max_dev, gantry_tilt_deg=tilt,
        z_min=float(zs.min()) if zs.size else None, z_max=float(zs.max()) if zs.size else None,
    )
    return geom, sorted_idx


def list_dicom_files(series_dir: Path) -> list[Path]:
    """DICOM files of a series directory (non-DICOM files such as licences are ignored)."""
    files = sorted(p for p in series_dir.iterdir() if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in (".dcm", ""))
    return [p for p in files if p.name.upper() != "LICENSE"]


# ----------------------------------------------------------------- classification
def classify_pet(description: str, image_type: Sequence[str], corrected: Sequence[str], units: str,
                 sop_class: str, is_axial: bool) -> tuple[str, list[str]]:
    """Classify a PT series as ``AC``, ``NAC``, ``REFORMAT``, ``NOT_PET`` or ``UNKNOWN``."""
    flags: list[str] = []
    itype = [x.upper() for x in image_type]
    if sop_class and sop_class not in PET_SOP_CLASSES:
        return "NOT_PET", [f"sop_class:{sop_class}"]
    if _PET_REFORMAT_RE.search(description) or "MIP" in itype or units == "MIP" or not is_axial:
        return "REFORMAT", flags
    if _NAC_RE.search(description):
        return "NAC", flags
    if "ATTN" in [c.upper() for c in corrected]:
        return "AC", flags
    if units in ("BQML", "GML"):
        flags.append("ac_inferred_from_units")
        return "AC", flags
    if _PET_AC_HINT_RE.search(description):
        flags.append("ac_inferred_from_description")
        return "AC", flags
    return "UNKNOWN", flags


def classify_ct(description: str, image_type: Sequence[str], sop_class: str, is_axial: bool,
                n_slices: int) -> str:
    """Classify a CT series as ``AXIAL``, ``LOCALIZER``, ``REFORMAT`` or ``OTHER``."""
    itype = [x.upper() for x in image_type]
    if sop_class and sop_class not in CT_SOP_CLASSES:
        return "OTHER"
    if "LOCALIZER" in itype or _CT_LOCALIZER_RE.search(description):
        return "LOCALIZER"
    if not is_axial or _CT_REFORMAT_RE.search(description) or "REFORMATTED" in itype:
        return "REFORMAT"
    if n_slices < 2:
        return "OTHER"
    return "AXIAL"


def ct_has_contrast(description: str, agent: str) -> bool:
    return bool((agent and not _CONTRAST_NONE_RE.match(agent.strip())) or _CT_CONTRAST_DESC_RE.search(description))


def ct_is_sharp(description: str, kernel: str) -> bool:
    return bool(_CT_SHARP_KERNEL_RE.search(kernel or "") or _CT_SHARP_DESC_RE.search(description))


# ----------------------------------------------------------------- per-series audit
_CT_TAGS = ["ImagePositionPatient", "ImageOrientationPatient", "Rows", "Columns", "PixelSpacing",
            "InstanceNumber", "ImageType", "SliceThickness"]


def audit_series(series_dir: str | Path, index_row: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit one complete series directory and return a flat record."""
    series_dir = Path(series_dir)
    files = list_dicom_files(series_dir)
    rec: dict[str, Any] = {
        "series_uid": series_dir.name, "study_uid": series_dir.parent.name,
        "patient_id": series_dir.parent.parent.name, "series_dir": str(series_dir),
        "audit_version": AUDIT_VERSION, "audited_at": time.time(),
        "complete_mtime": (series_dir / ".complete").stat().st_mtime if (series_dir / ".complete").exists() else None,
        "n_files": len(files), "audit_error": None,
    }
    if index_row:
        rec["index_image_count"] = index_row.get("index_image_count")
    if not files:
        rec.update(modality=(index_row or {}).get("modality"), usable=False, reasons="no_dicom_files", flags="")
        return rec
    try:
        first = pydicom.dcmread(files[0], stop_before_pixels=True)
        modality = _s(first.get("Modality"))
        if modality == "PT":
            headers = [first] + [pydicom.dcmread(f, stop_before_pixels=True) for f in files[1:]]
        else:
            headers = [first] + [pydicom.dcmread(f, stop_before_pixels=True, specific_tags=_CT_TAGS)
                                 for f in files[1:]]
    except Exception as exc:  # noqa: BLE001 - recorded in the audit
        rec.update(modality=(index_row or {}).get("modality"), usable=False, reasons="unreadable",
                   flags="", audit_error=f"{type(exc).__name__}: {exc}")
        return rec

    geom, sorted_idx = stack_geometry(headers)
    image_type = [str(x) for x in (first.get("ImageType") or [])]
    description = _s(first.get("SeriesDescription"))
    sop_class = _s(first.get("SOPClassUID"))
    rec.update({
        "modality": modality,
        "sop_class": sop_class,
        "series_description": description,
        "series_number": _f(first.get("SeriesNumber")),
        "protocol_name": _s(first.get("ProtocolName")),
        "study_description_dicom": _s(first.get("StudyDescription")),
        "image_type": "\\".join(image_type),
        "study_date": _s(first.get("StudyDate")),
        "series_date": _s(first.get("SeriesDate")),
        "series_time": _s(first.get("SeriesTime")),
        "manufacturer": _s(first.get("Manufacturer")),
        "model": _s(first.get("ManufacturerModelName")),
        "software": _s(first.get("SoftwareVersions")),
        "station": _s(first.get("StationName")),
        "kernel": _s("\\".join(map(str, first.get("ConvolutionKernel"))) if isinstance(
            first.get("ConvolutionKernel"), (list, pydicom.multival.MultiValue)) else first.get("ConvolutionKernel")),
        "reconstruction_method": _s(first.get("ReconstructionMethod")),
        "slice_thickness": _f(first.get("SliceThickness")),
        "frame_of_reference": _s(first.get("FrameOfReferenceUID")),
        "patient_weight_kg": _f(first.get("PatientWeight")),
        "patient_size_m": suvmod.normalise_height_m(_f(first.get("PatientSize"))),
        "patient_sex": suvmod.normalise_sex(first.get("PatientSex")),
        "patient_age": _s(first.get("PatientAge")),
        "transfer_syntax": _s(getattr(first.file_meta, "TransferSyntaxUID", "")),
        "number_of_frames": _f(first.get("NumberOfFrames")),
        "n_slices": geom.n_slices, "n_duplicate_positions": geom.n_duplicates,
        "n_other_geometry": geom.n_other_geometry, "rows": geom.rows, "cols": geom.cols,
        "pixel_spacing_row": geom.pixel_spacing[0] if geom.pixel_spacing else None,
        "pixel_spacing_col": geom.pixel_spacing[1] if geom.pixel_spacing else None,
        "slice_spacing": geom.slice_spacing, "spacing_uniform": geom.spacing_uniform,
        "max_spacing_deviation": geom.max_spacing_deviation,
        "orientation": ",".join(f"{x:g}" for x in geom.orientation) if geom.orientation else "",
        "is_axial": geom.is_axial, "gantry_tilt_deg": geom.gantry_tilt_deg,
        "z_min": geom.z_min, "z_max": geom.z_max,
        "z_extent_mm": (geom.z_max - geom.z_min) if geom.z_min is not None else None,
    })
    reasons: list[str] = []
    flags: list[str] = []
    if index_row and index_row.get("index_image_count") not in (None, "") and \
            int(index_row["index_image_count"]) != len(files):
        flags.append("file_count_differs_from_index")
    if geom.n_duplicates:
        flags.append("duplicate_slice_positions")
    if geom.n_other_geometry:
        flags.append("mixed_geometry_files")
    if not geom.spacing_uniform:
        flags.append("nonuniform_slice_spacing")
    if geom.gantry_tilt_deg is not None and geom.gantry_tilt_deg > 1.0:
        flags.append("gantry_tilt")

    if modality == "PT":
        sorted_headers = [headers[i] for i in sorted_idx] or headers
        meta = suvmod.PetQuantMeta.from_datasets(sorted_headers)
        units = (meta.units or "").upper()
        pet_class, cflags = classify_pet(description, image_type, list(meta.corrected_image), units,
                                         sop_class, geom.is_axial)
        flags += cflags
        res_dicom = suvmod.compute_suv(meta)
        # Quantifiability if the visit's technical form supplies a weight and confirms an MBq-coded dose.
        res_any_weight = suvmod.compute_suv(
            meta, weight_fallback_kg=70.0,
            dose_reference_mbq=meta.injected_dose_bq if meta.injected_dose_bq and meta.injected_dose_bq < 1e4 else None)
        rec.update({
            "units": units or None,
            "decay_correction": meta.decay_correction,
            "corrected_image": "\\".join(meta.corrected_image),
            "radiopharmaceutical": meta.radiopharmaceutical,
            "radionuclide": meta.radionuclide,
            "injected_dose_bq": meta.injected_dose_bq,
            "half_life_s": meta.half_life_s,
            "injection_time": suvmod.format_tod(meta.injection_time),
            "acquisition_time": suvmod.format_tod(meta.acquisition_time),
            "ge_scan_time": suvmod.format_tod(meta.ge_scan_time),
            "uptake_min": res_dicom.uptake_min,
            "philips_suv_factor": next((s.philips_suv_factor for s in meta.slices
                                        if s.philips_suv_factor is not None), None),
            "philips_bqml_factor": next((s.philips_bqml_factor for s in meta.slices
                                         if s.philips_bqml_factor is not None), None),
            "pet_class": pet_class,
            "is_delay": bool(_DELAY_RE.search(description)),
            "is_partial_body": bool(_PARTIAL_BODY_RE.search(description)),
            "is_transformed": bool(_TRANSFORMED_RE.search(description)),
            "is_vendor_original": "MIMVISTA" not in rec["manufacturer"].upper()
                                  and "DERIVED" not in [x.upper() for x in image_type],
            "quant_mode": res_dicom.mode,
            "suv_quantitative_dicom": res_dicom.quantitative,
            "suv_quantifiable_with_form": res_any_weight.quantitative,
            "suv_flags": _join(res_dicom.flags),
            "ct_class": None, "contrast_agent": None, "has_contrast": None, "sharp_kernel": None,
            "ac_ct_hint": None, "kvp": None, "tube_current": None,
        })
        if pet_class != "AC":
            reasons.append({"NAC": "non_attenuation_corrected", "REFORMAT": "reformat_or_mip",
                            "NOT_PET": "not_pet_image", "UNKNOWN": "correction_unknown"}[pet_class])
        if not res_any_weight.quantitative:
            reasons.append("not_quantifiable")
        if geom.n_slices < MIN_VOLUME_SLICES:
            reasons.append("too_few_slices")
        if rec["number_of_frames"] and rec["number_of_frames"] > 1:
            reasons.append("multiframe_unsupported")
    elif modality == "CT":
        agent = _s(first.get("ContrastBolusAgent"))
        ct_class = classify_ct(description, image_type, sop_class, geom.is_axial, geom.n_slices)
        kernel = rec["kernel"]
        rec.update({
            "ct_class": ct_class, "contrast_agent": agent or None,
            "has_contrast": ct_has_contrast(description, agent),
            "sharp_kernel": ct_is_sharp(description, kernel),
            "ac_ct_hint": bool(_CT_AC_HINT_RE.search(description)),
            "kvp": _f(first.get("KVP")), "tube_current": _f(first.get("XRayTubeCurrent")),
            "pet_class": None, "units": "HU", "quant_mode": None,
            "suv_quantitative_dicom": None, "suv_quantifiable_with_form": None,
            "is_delay": None, "is_partial_body": None, "is_transformed": None, "is_vendor_original": None,
        })
        if "DECOMPRESSED" in rec["image_type"].upper() or "SECONDARY" in rec["image_type"].upper():
            flags.append("derived_or_lossy_ct")
        if ct_class != "AXIAL":
            reasons.append(f"ct_{ct_class.lower()}")
        if geom.n_slices < MIN_VOLUME_SLICES:
            reasons.append("too_few_slices")
    else:
        reasons.append(f"modality_{modality or 'unknown'}")
    if not geom.is_axial and "reformat_or_mip" not in reasons and "ct_reformat" not in reasons:
        reasons.append("not_axial")
    rec["usable"] = not reasons
    rec["reasons"] = _join(reasons)
    rec["flags"] = _join(flags)
    return rec


def _audit_worker(args: tuple[str, dict[str, Any] | None]) -> dict[str, Any]:
    path, row = args
    try:
        return audit_series(path, row)
    except Exception as exc:  # noqa: BLE001 - never kill the pool on one bad series
        p = Path(path)
        return {"series_uid": p.name, "study_uid": p.parent.name, "patient_id": p.parent.parent.name,
                "series_dir": str(p), "audit_version": AUDIT_VERSION, "audited_at": time.time(),
                "usable": False, "reasons": "audit_failed", "flags": "",
                "audit_error": f"{type(exc).__name__}: {exc}"}


def run_series_audit(paths: Paths, index: pd.DataFrame, *, workers: int = 2, force: bool = False,
                     patients: Sequence[str] | None = None, status: StatusWriter | None = None) -> pd.DataFrame:
    """Audit every complete series that has not been audited yet; returns the full audit table."""
    out_path = paths.derived / "series_audit.parquet"
    existing = pd.read_parquet(out_path) if out_path.exists() and not force else pd.DataFrame()
    complete = discover_complete_series(paths.dicom)
    idx_rows = {r["series_uid"]: r for r in index.to_dict("records")}
    todo: list[tuple[str, dict[str, Any] | None]] = []
    done_uids: set[str] = set()
    if not existing.empty:
        cur = existing[(existing["audit_version"] == AUDIT_VERSION)
                       & existing["reasons"].fillna("").ne("audit_failed")]
        done_uids = set(cur["series_uid"])
        existing = cur
    for uid, d in complete.items():
        if uid not in idx_rows:
            continue
        if patients and idx_rows[uid]["patient_id"] not in patients:
            continue
        if uid in done_uids:
            continue
        todo.append((str(d), idx_rows[uid]))
    status = status or StatusWriter("audit", directory=paths.status)
    status.set(total=len(todo), done=0, message=f"auditing {len(todo)} new series", extra={
        "complete_series": len(complete), "already_audited": len(done_uids)})
    log.info("series audit: %d complete, %d already audited, %d to audit", len(complete), len(done_uids), len(todo))
    records: list[dict[str, Any]] = []
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, workers),
                                 mp_context=worker_context()) as ex:
            futs = [ex.submit(_audit_worker, t) for t in todo]
            for fut in as_completed(futs):
                r = fut.result()
                records.append(r)
                status.step(message=f"{r.get('patient_id')} {r.get('modality')} {r.get('series_description', '')}")
    new = pd.DataFrame(records)
    table = pd.concat([existing, new], ignore_index=True) if not existing.empty else new
    if table.empty:
        return table
    table = table.drop_duplicates("series_uid", keep="last")
    meta_cols = index[["series_uid", "study_description", "index_description"]]
    table = table.drop(columns=[c for c in ("study_description", "index_description") if c in table.columns])
    table = table.merge(meta_cols, on="series_uid", how="left")
    table = table.sort_values(["patient_id", "study_uid", "modality", "series_uid"]).reset_index(drop=True)
    _atomic_parquet(table, out_path)
    n_err = int(table["audit_error"].notna().sum()) if "audit_error" in table else 0
    status.set(extra={"audited_series": len(table), "audit_errors": n_err,
                      "usable_pet": int(((table["modality"] == "PT") & table["usable"]).sum()),
                      "usable_ct": int(((table["modality"] == "CT") & table["usable"]).sum())})
    status.set(message=f"{len(table)} series audited ({len(new)} new); assigning visits")
    return table


# ----------------------------------------------------------------- visit assignment
def estimate_form_shift_modes(pet_days: dict[int, list[float]], forms: Sequence[FormVisit],
                              min_share: float = 0.02) -> list[float]:
    """Frequent constant day offsets between manifest offsets and form imaging days.

    For each patient whose form examinations are matched by exactly one shift,
    that shift is collected; shifts seen in at least ``min_share`` of these
    patients (and at least three) are returned, most frequent first.
    """
    by_case: dict[int, list[FormVisit]] = {}
    for fv in forms:
        by_case.setdefault(fv.case_number, []).append(fv)
    counts: Counter[float] = Counter()
    for cn, fvs in by_case.items():
        days = np.asarray(pet_days.get(cn, []), dtype=float)
        if days.size == 0:
            continue
        cand: dict[float, int] = {}
        for s in {float(d - fv.day) for d in days for fv in fvs}:
            cand[s] = sum(int(np.min(np.abs(days - (fv.day + s))) <= FORM_DAY_TOLERANCE) for fv in fvs)
        best = max(cand.values())
        winners = [s for s, v in cand.items() if v == best]
        if len(winners) == 1 and best == len(fvs) and len(fvs) >= 2:
            counts[winners[0]] += 1
    if not counts:
        return [0.0]
    total = sum(counts.values())
    modes = [s for s, c in counts.most_common() if c >= max(3, min_share * total)]
    return modes or [counts.most_common(1)[0][0]]


def match_form_days(days: Sequence[float], fvs: Sequence[FormVisit], modes: Sequence[float]
                    ) -> tuple[float | None, dict[str, float], list[str]]:
    """Choose a day shift for one patient and map form time points to manifest days."""
    flags: list[str] = []
    arr = np.asarray(sorted(days), dtype=float)
    if arr.size == 0 or not fvs:
        return None, {}, flags
    best_key, best_shift, best_map = None, None, {}
    for rank, s in enumerate(modes):
        mapping: dict[str, float] = {}
        err = 0.0
        for fv in fvs:
            target = fv.day + s
            j = int(np.argmin(np.abs(arr - target)))
            e = abs(arr[j] - target)
            if e <= FORM_DAY_TOLERANCE and fv.timepoint not in mapping:
                mapping[fv.timepoint] = float(arr[j])
                err += e
        key = (len(mapping), -err, -rank)
        if best_key is None or key > best_key:
            best_key, best_shift, best_map = key, s, mapping
    if not best_map:
        return None, {}, ["form_days_unmatched"]
    if "pre" in best_map and "post" in best_map and best_map["post"] <= best_map["pre"]:
        flags.append("form_order_inconsistent")
        best_map.pop("post")
    if len(best_map) < len({fv.timepoint for fv in fvs}):
        flags.append("form_visit_without_pet_day")
    return best_shift, best_map, flags


def heuristic_visit_days(days: Sequence[float]) -> dict[str, float]:
    """Earliest PET day is ``pre``; first day 60-300 days later is ``post``."""
    arr = sorted(days)
    if not arr:
        return {}
    out = {"pre": float(arr[0])}
    for d in arr[1:]:
        if POST_GAP_RANGE_DAYS[0] <= d - arr[0] <= POST_GAP_RANGE_DAYS[1]:
            out["post"] = float(d)
            break
    return out


def _pet_rank_key(r: pd.Series, ct_pair: tuple) -> tuple:
    """Sort key for PET candidates of one visit (larger is better)."""
    return (
        bool(r.get("usable")),
        bool(r.get("suv_quantifiable_with_form")),
        not bool(r.get("is_delay")),
        not bool(r.get("is_partial_body")),
        not bool(r.get("is_transformed")),
        bool(r.get("is_vendor_original")),
        round(_num(r.get("z_extent_mm")) / 100.0),
        ct_pair,
        bool(r.get("suv_quantitative_dicom")),
        int(_num(r.get("n_slices"))),
        str(r.get("series_uid")),
    )


def _coverage(pet: pd.Series, ct: pd.Series) -> float:
    """Fraction of the PET axial extent covered by the CT (one PET slice of tolerance)."""
    try:
        p0, p1 = float(pet["z_min"]), float(pet["z_max"])
        c0, c1 = float(ct["z_min"]), float(ct["z_max"])
    except (TypeError, ValueError, KeyError):
        return 0.0
    if any(np.isnan([p0, p1, c0, c1])) or p1 <= p0:
        return 0.0
    tol = _num(pet.get("slice_spacing"))
    overlap = min(p1, c1 + tol) - max(p0, c0 - tol)
    return float(np.clip(overlap / (p1 - p0), 0.0, 1.0))


def _z_mismatch(pet: pd.Series, ct: pd.Series) -> float:
    """Sum of absolute differences of the axial start and end positions (mm)."""
    try:
        v = abs(float(pet["z_min"]) - float(ct["z_min"])) + abs(float(pet["z_max"]) - float(ct["z_max"]))
    except (TypeError, ValueError, KeyError):
        return 1e6
    return 1e6 if np.isnan(v) else v


def _same_for(pet: pd.Series, ct: pd.Series) -> bool:
    return bool(ct.get("frame_of_reference")) and ct.get("frame_of_reference") == pet.get("frame_of_reference")


def _ct_rank_key(pet: pd.Series, ct: pd.Series, same_study: bool) -> tuple:
    """Sort key for CT candidates paired with a chosen PET (larger is better)."""
    cov = _coverage(pet, ct)
    return (
        cov >= CT_FULL_COVERAGE,
        same_study or _same_for(pet, ct),
        not bool(ct.get("has_contrast")),
        not bool(ct.get("sharp_kernel")),
        bool(ct.get("ac_ct_hint")),
        _same_for(pet, ct),
        round(cov, 1),
        -round(_z_mismatch(pet, ct) / 10.0),
        -_num(ct.get("slice_spacing"), _num(ct.get("slice_thickness"), 99.0)),
        int(_num(ct.get("n_slices"))),
        str(ct.get("series_uid")),
    )


def _ct_pair_quality(pet: pd.Series, cts: Sequence[tuple[pd.Series, str]]) -> tuple:
    """How well the best available CT of the day pairs with a PET candidate."""
    best: tuple = (False, False, -1e6)
    for ct, study in cts:
        cov = _coverage(pet, ct)
        if cov < CT_MIN_COVERAGE:
            continue
        q = (cov >= CT_FULL_COVERAGE, study == pet.get("study_uid") or _same_for(pet, ct),
             -round(_z_mismatch(pet, ct) / 10.0))
        best = max(best, q)
    return best


def build_visits(audit: pd.DataFrame, index: pd.DataFrame, manifest: pd.DataFrame,
                 forms: Sequence[FormVisit], *, finished: bool,
                 patients: Sequence[str] | None = None,
                 not_done_by_case: dict[int, set[str]] | None = None) -> pd.DataFrame:
    """One row per patient and visit with the chosen PET and CT series and QC flags."""
    idx = index.merge(manifest[["series_uid", "offset_days", "manifest_sex"]], on="series_uid", how="left")
    study_off = manifest.groupby("study_uid")["offset_days"].first()
    idx["offset_days"] = idx["offset_days"].fillna(idx["study_uid"].map(study_off))
    audit = audit.copy() if not audit.empty else pd.DataFrame(columns=["series_uid"])
    audited = set(audit["series_uid"])
    a_by_uid = {r["series_uid"]: r for _, r in audit.iterrows()} if not audit.empty else {}
    sex_by_pid = manifest.groupby("patient_id")["manifest_sex"].first().to_dict()

    pet_idx = idx[idx["modality"] == "PT"]
    pet_days: dict[int, list[float]] = {}
    for pid, g in pet_idx.groupby("patient_id"):
        pet_days[case_from_patient_id(pid)] = sorted({float(x) for x in g["offset_days"].dropna()})
    modes = estimate_form_shift_modes(pet_days, forms)
    log.info("form/manifest day-offset modes: %s", modes)
    forms_by_case: dict[int, list[FormVisit]] = {}
    for fv in forms:
        forms_by_case.setdefault(fv.case_number, []).append(fv)

    rows: list[dict[str, Any]] = []
    for pid, g in pet_idx.groupby("patient_id"):
        if patients and pid not in patients:
            continue
        cn = case_from_patient_id(pid)
        days = pet_days.get(cn, [])
        fvs = forms_by_case.get(cn, [])
        shift, form_map, pflags = match_form_days(days, fvs, modes)
        heur = heuristic_visit_days(days)
        not_done = (not_done_by_case or {}).get(cn, set())
        if form_map:
            vmap, source = dict(form_map), {k: "form" for k in form_map}
            lo, hi = POST_GAP_RANGE_DAYS
            if "pre" not in vmap and "post" in vmap:
                cands = [d for d in days if lo <= vmap["post"] - d <= hi]
                if cands and "pre" not in not_done:
                    vmap["pre"], source["pre"] = max(cands), "heuristic"
                    pflags.append("pre_day_by_heuristic")
                elif cands:
                    pflags.append("pre_pet_present_but_form_not_done")
            if "post" not in vmap and "pre" in vmap:
                cands = [d for d in days if lo <= d - vmap["pre"] <= hi]
                if cands and "post" not in not_done:
                    vmap["post"], source["post"] = min(cands), "heuristic"
                    pflags.append("post_day_by_heuristic")
                elif cands:
                    pflags.append("post_pet_present_but_form_not_done")
        else:
            vmap, source = dict(heur), {k: "heuristic" for k in heur}
            if days:
                pflags.append("visit_by_heuristic")
        if form_map and heur and any(k in form_map and k in heur and form_map[k] != heur[k] for k in ("pre", "post")):
            pflags.append("form_heuristic_disagree")
        used_days = set(vmap.values())
        other_days = [d for d in days if d not in used_days]
        for visit in ("pre", "post"):
            if visit not in vmap:
                continue
            day = vmap[visit]
            row = _select_visit(pid, visit, day, idx, a_by_uid, audited, finished)
            fv = next((f for f in fvs if f.timepoint == visit), None)
            row.update({
                "patient_id": pid, "case_number": cn, "visit": visit, "offset_days": day,
                "visit_source": source[visit], "form_day": fv.day if fv else None,
                "form_shift_days": shift,
                "interval_days": (day - vmap["pre"]) if (visit == "post" and "pre" in vmap) else None,
                "other_pet_days": ";".join(f"{d:g}" for d in other_days),
                "form_weight_kg": fv.weight_kg if fv else None,
                "form_height_cm": fv.height_cm if fv else None,
                "form_dose_mbq": fv.dose_mbq if fv else None,
                "form_uptake_min": _form_uptake(fv),
                "manifest_sex": sex_by_pid.get(pid),
            })
            row["qc_flags"] = _join(pflags + row.pop("_flags"))
            rows.append(row)
    cols_first = ["patient_id", "case_number", "visit", "offset_days", "interval_days", "visit_source",
                  "ready", "pending_reason", "pet_series_uid", "ct_series_uid", "qc_flags"]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[cols_first + [c for c in df.columns if c not in cols_first]]
    return df.sort_values(["patient_id", "visit"], key=lambda s: s.map({"pre": 0, "post": 1}) if s.name == "visit" else s
                          ).reset_index(drop=True)


def _form_uptake(fv: FormVisit | None) -> float | None:
    if fv is None:
        return None
    a, b = _hhmm_to_min(fv.injection_hhmm), _hhmm_to_min(fv.emission_start_hhmm)
    if a is None or b is None:
        return None
    d = b - a
    if d < -720:
        d += 1440
    return d


def _select_visit(pid: str, visit: str, day: float, idx: pd.DataFrame, a_by_uid: dict[str, pd.Series],
                  audited: set[str], finished: bool) -> dict[str, Any]:
    """Choose PET and CT series for one visit day."""
    flags: list[str] = []
    day_rows = idx[(idx["patient_id"] == pid) & (idx["offset_days"] == day)]
    studies = sorted(day_rows["study_uid"].unique())
    pt_rows = day_rows[day_rows["modality"] == "PT"]
    pending_pt = [u for u in pt_rows["series_uid"] if u not in audited]
    pet_cands = [a_by_uid[u] for u in pt_rows["series_uid"] if u in a_by_uid]
    ct_rows = day_rows[day_rows["modality"] == "CT"]
    day_cts = [(a_by_uid[u], st) for u, st in zip(ct_rows["series_uid"], ct_rows["study_uid"])
               if u in a_by_uid and a_by_uid[u].get("ct_class") == "AXIAL" and bool(a_by_uid[u].get("usable"))]
    row: dict[str, Any] = {"study_uids": ";".join(studies), "n_pet_series": len(pt_rows),
                           "pet_series_uid": None, "ct_series_uid": None}
    ranked = sorted(pet_cands, key=lambda r: _pet_rank_key(r, _ct_pair_quality(r, day_cts)), reverse=True)
    usable = [r for r in ranked if bool(r.get("usable"))]
    row["pet_alternatives"] = json.dumps([
        {"series_uid": r["series_uid"], "description": r.get("series_description"), "class": r.get("pet_class"),
         "units": r.get("units"), "usable": bool(r.get("usable")), "reasons": r.get("reasons")}
        for r in ranked])
    pet = usable[0] if usable else None
    if pet is None:
        flags.append("no_usable_ac_pet" if pet_cands else "no_audited_pet")
    else:
        row.update({
            "pet_series_uid": pet["series_uid"], "pet_study_uid": pet["study_uid"],
            "pet_description": pet.get("series_description"), "pet_manufacturer": pet.get("manufacturer"),
            "pet_model": pet.get("model"), "pet_units": pet.get("units"), "pet_quant_mode": pet.get("quant_mode"),
            "pet_decay_correction": pet.get("decay_correction"),
            "pet_suv_quantitative_dicom": bool(pet.get("suv_quantitative_dicom")),
            "pet_n_slices": pet.get("n_slices"), "pet_z_extent_mm": pet.get("z_extent_mm"),
            "pet_pixel_spacing": pet.get("pixel_spacing_row"), "pet_slice_spacing": pet.get("slice_spacing"),
            "pet_uptake_min": pet.get("uptake_min"), "pet_weight_kg": pet.get("patient_weight_kg"),
            "pet_injected_dose_bq": pet.get("injected_dose_bq"), "pet_series_dir": pet.get("series_dir"),
            "pet_flags": _join([pet.get("flags") or "", pet.get("suv_flags") or ""]),
        })
        if pet.get("is_delay"):
            flags.append("pet_delayed_acquisition")
        if pet.get("is_partial_body"):
            flags.append("pet_partial_body_acquisition")
        if pet.get("is_transformed"):
            flags.append("pet_transformed_series")
        if not pet.get("suv_quantitative_dicom"):
            flags.append("pet_requires_form_metadata")
        if _num(pet.get("z_extent_mm")) < 400:
            flags.append("pet_limited_axial_coverage")

    # CT candidates: same study as the PET first, other same-day studies second.
    pending_ct = [u for u in ct_rows["series_uid"] if u not in audited]
    if pet is not None:
        ct_cands = [(r, _coverage(pet, r), st == pet["study_uid"]) for r, st in day_cts]
        ok = [c for c in ct_cands if c[1] >= CT_MIN_COVERAGE]
        ok.sort(key=lambda c: _ct_rank_key(pet, c[0], c[2]), reverse=True)
        row["ct_alternatives"] = json.dumps([
            {"series_uid": r["series_uid"], "description": r.get("series_description"), "coverage": round(cov, 3),
             "same_study": same, "slice_thickness": r.get("slice_thickness"), "kernel": r.get("kernel"),
             "contrast": bool(r.get("has_contrast")), "eligible": cov >= CT_MIN_COVERAGE}
            for r, cov, same in sorted(ct_cands, key=lambda c: _ct_rank_key(pet, c[0], c[2]), reverse=True)])
        if ok:
            ct, cov, same = ok[0]
            row.update({
                "ct_series_uid": ct["series_uid"], "ct_study_uid": ct["study_uid"],
                "ct_description": ct.get("series_description"), "ct_coverage": cov, "ct_same_study": same,
                "ct_same_frame_of_reference": _same_for(pet, ct),
                "ct_z_mismatch_mm": _z_mismatch(pet, ct),
                "ct_slice_thickness": ct.get("slice_thickness"), "ct_slice_spacing": ct.get("slice_spacing"),
                "ct_kernel": ct.get("kernel"), "ct_contrast": bool(ct.get("has_contrast")),
                "ct_sharp_kernel": bool(ct.get("sharp_kernel")), "ct_manufacturer": ct.get("manufacturer"),
                "ct_model": ct.get("model"), "ct_n_slices": ct.get("n_slices"), "ct_series_dir": ct.get("series_dir"),
                "ct_flags": ct.get("flags") or "",
            })
            if cov < CT_FULL_COVERAGE:
                flags.append("ct_partial_coverage")
            if not same:
                flags.append("ct_from_other_study_same_day")
            if ct.get("has_contrast"):
                flags.append("ct_contrast_enhanced")
            if ct.get("sharp_kernel"):
                flags.append("ct_sharp_kernel")
        else:
            if pending_ct and not finished:
                flags.append("ct_pending")
            else:
                flags.append("no_ct" if not ct_rows.size else "no_matching_ct")
    else:
        row["ct_alternatives"] = "[]"

    pending: list[str] = []
    if not finished:
        if pending_pt:
            pending.append(f"pet_downloading:{len(pending_pt)}")
        if pending_ct:
            pending.append(f"ct_downloading:{len(pending_ct)}")
    elif pending_pt or pending_ct:
        flags.append("series_missing_after_download")
    row["pending_reason"] = ";".join(pending)
    row["ready"] = bool(pet is not None and not pending)
    row["_flags"] = flags
    return row


def run_visit_assignment(paths: Paths, audit: pd.DataFrame, index: pd.DataFrame,
                         patients: Sequence[str] | None = None) -> pd.DataFrame:
    """Build ``visits.parquet`` from the audit table and the study-time metadata."""
    manifest = load_manifest(paths.manifest_digest)
    form_dirs = [paths.forms_sample, paths.forms_honest_broker]
    forms = load_form_visits(form_dirs)
    finished = download_finished(paths.download_state)
    visits = build_visits(audit, index, manifest, forms, finished=finished, patients=patients,
                          not_done_by_case=load_form_not_done(form_dirs))
    out = paths.derived / "visits.parquet"
    if patients and out.exists():
        old = pd.read_parquet(out)
        old = old[~old["patient_id"].isin(patients)]
        visits = pd.concat([old, visits], ignore_index=True).sort_values(["patient_id", "visit"]).reset_index(drop=True)
    _atomic_parquet(visits, out)
    return visits


def summarise_visits(visits: pd.DataFrame) -> dict[str, Any]:
    """Counts used for status reporting."""
    if visits.empty:
        return {}
    per = visits.groupby("patient_id")["visit"].apply(set)
    return {
        "patients": int(visits["patient_id"].nunique()),
        "visits": int(len(visits)),
        "pre_only": int(sum(v == {"pre"} for v in per)),
        "pre_and_post": int(sum(v == {"pre", "post"} for v in per)),
        "post_only": int(sum(v == {"post"} for v in per)),
        "ready": int(visits["ready"].sum()),
        "with_pet": int(visits["pet_series_uid"].notna().sum()),
        "with_ct": int(visits["ct_series_uid"].notna().sum()),
        "visit_by_form": int((visits["visit_source"] == "form").sum()),
    }


# ----------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="re-audit every series")
    ap.add_argument("--patients", nargs="*", default=None, help="restrict to these PatientIDs")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    paths = get_paths()
    index = load_series_index(paths.series_index)
    st = StatusWriter("audit", directory=paths.status)
    try:
        audit = run_series_audit(paths, index, workers=args.workers, force=args.force, patients=args.patients,
                                 status=st)
        visits = run_visit_assignment(paths, audit, index, patients=args.patients)
    except Exception as exc:
        st.fail(f"{type(exc).__name__}: {exc}")
        raise
    summary = summarise_visits(visits)
    st.set(extra={"visits": summary})
    st.finish(message=f"{len(audit)} series audited; {summary.get('visits', 0)} visits "
                      f"({summary.get('ready', 0)} ready)")
    log.info("visit summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
