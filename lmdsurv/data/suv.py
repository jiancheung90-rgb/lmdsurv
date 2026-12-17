"""Standardized uptake value (SUV) quantification from PET DICOM metadata.

The module turns stored PET voxel values into body-weight SUV (``SUVbw``) and,
when height and sex are known, lean-body-mass SUV (``SUL``, Janmahasatian lean
body mass).  It understands the vendor conventions found in multicentre FDG
PET archives:

* ``Units = BQML``: activity concentration in Bq/mL.  SUV is computed with the
  decay-corrected body-weight formula::

      SUVbw = A * W[g] / (D0 * exp(-ln2 * (t_ref - t_inj) / T_half))

  where the reference time ``t_ref`` follows ``DecayCorrection`` (0054,1102):
  ``START`` -> series/scan start, ``ADMIN`` -> injection time (no decay),
  ``NONE`` -> acquisition time of each slice.
* ``Units = CNTS`` on Philips systems: the private SUV scale factor
  (7053,1000) converts rescaled counts (``stored * RescaleSlope +
  RescaleIntercept``, slope applied once and per slice) directly to SUVbw.  The
  factor already contains body weight, injected dose and decay, so no further
  decay or weight step is applied, whatever ``DecayCorrection`` says.  The
  private activity concentration factor (7053,1009) converts rescaled counts
  to Bq/mL and is used as a cross-check (or as a fallback when 7053,1000 is
  absent).  Re-exports that store SUV (``Units = GML``) are taken as native
  SUV even if the private factor was copied along.
* ``Units = GML``: the stored values are already SUVbw (g/mL); they are kept
  as is ("native SUV").
* Any other unit (``PROPCPS``, ``PROPCNTS``, ``CPS``, non-Philips ``CNTS`` ...)
  is not quantitative and is reported as such.

When the injected-dose or timing metadata are missing or internally
inconsistent, SUV is never recomputed; only series that are already in SUV
units are kept, subject to an intensity plausibility check.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Sequence

import numpy as np

log = logging.getLogger("lmdsurv.data.suv")

#: Physical half-life of fluorine-18 in seconds (109.77 min).
F18_HALF_LIFE_S = 6586.2

#: Plausible ranges used for metadata consistency checks.
DOSE_RANGE_BQ = (37e6, 1.2e9)            # 1 mCi .. ~32 mCi
WEIGHT_RANGE_KG = (25.0, 250.0)
HEIGHT_RANGE_M = (1.2, 2.2)
UPTAKE_PLAUSIBLE_MIN = (40.0, 120.0)     # flagged (not rejected) outside this window
UPTAKE_HARD_LIMIT_MIN = (20.0, 300.0)    # outside this window the timing is inconsistent
HALF_LIFE_TOLERANCE = 0.05               # relative tolerance around the F-18 half-life
PHILIPS_CROSSCHECK_TOLERANCE = 0.10      # relative disagreement between 7053,1000 and recomputed SUV
DOSE_MBQ_CONFIRM_TOLERANCE = 0.20        # agreement needed to accept a DICOM dose recorded in MBq

#: Units that represent activity concentration (Bq/mL).
ACTIVITY_UNITS = {"BQML"}
#: Units that already represent body-weight SUV.
SUV_UNITS = {"GML"}

# Quantification modes.
MODE_COMPUTED = "computed_bqml"            # SUV from Bq/mL + dose/time/weight
MODE_PHILIPS_SUV = "philips_suv_factor"    # private 7053,1000
MODE_PHILIPS_BQML = "philips_bqml_factor"  # private 7053,1009 -> Bq/mL -> SUV
MODE_NATIVE = "native_suv"                 # stored values already SUV
MODE_NONE = "not_quantitative"

QUANTITATIVE_MODES = (MODE_COMPUTED, MODE_PHILIPS_SUV, MODE_PHILIPS_BQML, MODE_NATIVE)


# --------------------------------------------------------------------------- helpers
def _to_float(value: Any) -> float | None:
    """Convert a DICOM value (DS/IS/str/bytes/None) to float, ``None`` if impossible."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("ascii", errors="ignore").strip("\x00 ")
        except Exception:  # noqa: BLE001
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _to_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("ascii", errors="ignore")
    s = str(value).strip().strip("\x00").strip()
    return s or None


def parse_dicom_date(value: Any) -> date | None:
    """Parse a DICOM DA value (``YYYYMMDD``)."""
    s = _to_str(value)
    if not s:
        return None
    s = s.replace("-", "").replace(".", "")[:8]
    try:
        return datetime.strptime(s, "%Y%m%d").date()
    except ValueError:
        return None


def parse_dicom_time(value: Any) -> timedelta | None:
    """Parse a DICOM TM value (``HHMMSS.ffffff``, also ``HH:MM:SS``) as time since midnight."""
    s = _to_str(value)
    if not s:
        return None
    s = s.replace(":", "")
    frac = 0.0
    if "." in s:
        s, f = s.split(".", 1)
        try:
            frac = float("0." + "".join(ch for ch in f if ch.isdigit())) if f else 0.0
        except ValueError:
            frac = 0.0
    if not s.isdigit() or len(s) < 2:
        return None
    s = s.ljust(6, "0")[:6]
    hh, mm, ss = int(s[0:2]), int(s[2:4]), int(s[4:6])
    if hh > 23 or mm > 59 or ss > 60:
        return None
    return timedelta(hours=hh, minutes=mm, seconds=ss + frac)


def parse_dicom_datetime_time(value: Any) -> timedelta | None:
    """Time-of-day component of a DICOM DT value (``YYYYMMDDHHMMSS.ffffff``)."""
    s = _to_str(value)
    if not s or len(s) < 10:
        return None
    s = s.split("+")[0].split("-")[0]
    return parse_dicom_time(s[8:])


def combine(day: date | None, tod: timedelta | None) -> datetime | None:
    """Combine a calendar date and a time of day."""
    if day is None or tod is None:
        return None
    return datetime(day.year, day.month, day.day) + tod


def decay_factor(elapsed_s: float, half_life_s: float = F18_HALF_LIFE_S) -> float:
    """Fraction of activity remaining after ``elapsed_s`` seconds."""
    return math.exp(-math.log(2.0) * elapsed_s / half_life_s)


def lean_body_mass_kg(weight_kg: float, height_m: float, sex: str) -> float | None:
    """Lean body mass by the Janmahasatian formula.

    ``LBM = 9270 W / (6680 + 216 BMI)`` for men and ``9270 W / (8780 + 244 BMI)``
    for women, with ``BMI = W / H^2`` (kg, m).  Returns ``None`` for unknown sex
    or implausible inputs.
    """
    if weight_kg is None or height_m is None or sex is None:
        return None
    if not (WEIGHT_RANGE_KG[0] <= weight_kg <= WEIGHT_RANGE_KG[1]):
        return None
    if not (HEIGHT_RANGE_M[0] <= height_m <= HEIGHT_RANGE_M[1]):
        return None
    bmi = weight_kg / (height_m ** 2)
    s = sex.strip().upper()[:1]
    if s == "M":
        return 9270.0 * weight_kg / (6680.0 + 216.0 * bmi)
    if s == "F":
        return 9270.0 * weight_kg / (8780.0 + 244.0 * bmi)
    return None


def normalise_height_m(value: float | None) -> float | None:
    """Interpret a height that may have been entered in metres or centimetres."""
    if value is None or value <= 0:
        return None
    h = value / 100.0 if value > 3.0 else value
    return h if HEIGHT_RANGE_M[0] <= h <= HEIGHT_RANGE_M[1] else None


def normalise_sex(value: Any) -> str | None:
    s = _to_str(value)
    if not s:
        return None
    s = s.upper()[:1]
    return s if s in ("M", "F") else None


# --------------------------------------------------------------------------- metadata
@dataclass
class PetSliceMeta:
    """Per-slice quantities that can vary within a PET series."""

    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    acquisition_time: timedelta | None = None
    acquisition_date: date | None = None
    philips_suv_factor: float | None = None
    philips_bqml_factor: float | None = None
    frame_duration_ms: float | None = None


@dataclass
class PetQuantMeta:
    """Series-level PET quantification metadata extracted from DICOM headers."""

    manufacturer: str | None = None
    model: str | None = None
    units: str | None = None
    decay_correction: str | None = None
    corrected_image: tuple[str, ...] = ()
    series_date: date | None = None
    series_time: timedelta | None = None
    acquisition_date: date | None = None
    acquisition_time: timedelta | None = None
    ge_scan_time: timedelta | None = None
    injection_time: timedelta | None = None
    injection_date: date | None = None
    injected_dose_bq: float | None = None
    half_life_s: float | None = None
    radiopharmaceutical: str | None = None
    radionuclide: str | None = None
    weight_kg: float | None = None
    height_m: float | None = None
    sex: str | None = None
    slices: list[PetSliceMeta] = field(default_factory=list)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_datasets(cls, datasets: Sequence[Any]) -> "PetQuantMeta":
        """Build metadata from the (header-only) datasets of one PET series, in slice order."""
        if not datasets:
            raise ValueError("empty PET series")
        ds = datasets[0]
        meta = cls()
        meta.manufacturer = _to_str(ds.get("Manufacturer"))
        meta.model = _to_str(ds.get("ManufacturerModelName"))
        meta.units = (_to_str(ds.get("Units")) or "").upper() or None
        meta.decay_correction = (_to_str(ds.get("DecayCorrection")) or "").upper() or None
        ci = ds.get("CorrectedImage")
        if ci is not None:
            meta.corrected_image = tuple(str(x).upper() for x in (ci if not isinstance(ci, str) else [ci]))
        meta.series_date = parse_dicom_date(ds.get("SeriesDate")) or parse_dicom_date(ds.get("StudyDate"))
        meta.series_time = parse_dicom_time(ds.get("SeriesTime"))
        meta.acquisition_date = parse_dicom_date(ds.get("AcquisitionDate"))
        ge = ds.get((0x0009, 0x100D))
        if ge is not None:
            meta.ge_scan_time = parse_dicom_datetime_time(ge.value)
        rp_seq = ds.get("RadiopharmaceuticalInformationSequence")
        if rp_seq:
            rp = rp_seq[0]
            meta.injection_time = parse_dicom_time(rp.get("RadiopharmaceuticalStartTime"))
            dt_val = rp.get("RadiopharmaceuticalStartDateTime")
            if dt_val:
                meta.injection_date = parse_dicom_date(str(dt_val)[:8])
                if meta.injection_time is None:
                    meta.injection_time = parse_dicom_datetime_time(dt_val)
            meta.injected_dose_bq = _to_float(rp.get("RadionuclideTotalDose"))
            meta.half_life_s = _to_float(rp.get("RadionuclideHalfLife"))
            meta.radiopharmaceutical = _to_str(rp.get("Radiopharmaceutical"))
            code = rp.get("RadionuclideCodeSequence")
            if code:
                meta.radionuclide = _to_str(code[0].get("CodeMeaning"))
        meta.weight_kg = _to_float(ds.get("PatientWeight"))
        meta.height_m = normalise_height_m(_to_float(ds.get("PatientSize")))
        meta.sex = normalise_sex(ds.get("PatientSex"))
        for d in datasets:
            acq_time = parse_dicom_time(d.get("AcquisitionTime"))
            if acq_time is not None and acq_time.total_seconds() == 0:
                acq_time = None          # 00:00:00 is used as an empty placeholder by some exporters
            s = PetSliceMeta(
                rescale_slope=_to_float(d.get("RescaleSlope")) or 1.0,
                rescale_intercept=_to_float(d.get("RescaleIntercept")) or 0.0,
                acquisition_time=acq_time,
                acquisition_date=parse_dicom_date(d.get("AcquisitionDate")),
                frame_duration_ms=_to_float(d.get("ActualFrameDuration")),
            )
            if (0x7053, 0x1000) in d:
                s.philips_suv_factor = _to_float(d[(0x7053, 0x1000)].value)
            if (0x7053, 0x1009) in d:
                s.philips_bqml_factor = _to_float(d[(0x7053, 0x1009)].value)
            meta.slices.append(s)
        acq = [s.acquisition_time for s in meta.slices if s.acquisition_time is not None]
        meta.acquisition_time = min(acq) if acq else None
        return meta

    @property
    def is_philips(self) -> bool:
        return "PHILIPS" in (self.manufacturer or "").upper()

    @property
    def is_ge(self) -> bool:
        m = (self.manufacturer or "").upper()
        return m.startswith("GE") or "GENERAL ELECTRIC" in m

    @property
    def has_philips_suv_factor(self) -> bool:
        return any(s.philips_suv_factor is not None and s.philips_suv_factor > 0 for s in self.slices)

    @property
    def has_philips_bqml_factor(self) -> bool:
        return any(s.philips_bqml_factor is not None and s.philips_bqml_factor > 0 for s in self.slices)

    def summary(self) -> dict[str, Any]:
        """Flat JSON-friendly summary (without per-slice detail)."""
        d = asdict(self)
        d.pop("slices", None)
        for k, v in list(d.items()):
            if isinstance(v, (date, datetime)):
                d[k] = v.isoformat()
            elif isinstance(v, timedelta):
                d[k] = format_tod(v)
            elif isinstance(v, tuple):
                d[k] = list(v)
        d["n_slices"] = len(self.slices)
        d["has_philips_suv_factor"] = self.has_philips_suv_factor
        d["has_philips_bqml_factor"] = self.has_philips_bqml_factor
        return d


def format_tod(t: timedelta | None) -> str | None:
    """Format a time of day as ``HH:MM:SS``."""
    if t is None:
        return None
    total = int(round(t.total_seconds())) % 86400
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def classify_units(meta: PetQuantMeta) -> str:
    """Quantification mode implied by the stored units (before checking dose/time/weight)."""
    units = (meta.units or "").upper()
    if units in SUV_UNITS:
        return MODE_NATIVE
    if units in ACTIVITY_UNITS:
        return MODE_COMPUTED
    if units == "CNTS" and meta.is_philips:
        if meta.has_philips_suv_factor:
            return MODE_PHILIPS_SUV
        if meta.has_philips_bqml_factor:
            return MODE_PHILIPS_BQML
    return MODE_NONE


# --------------------------------------------------------------------------- SUV factors
@dataclass
class SuvResult:
    """Outcome of SUV quantification for one PET series.

    ``slice_factors[i]`` multiplies the *rescaled* stored values of slice ``i``
    (``stored * RescaleSlope + RescaleIntercept``) to give SUVbw.  ``None`` means
    the series could not be quantified.
    """

    mode: str
    slice_factors: list[float] | None
    flags: list[str] = field(default_factory=list)
    weight_kg: float | None = None
    weight_source: str | None = None
    height_m: float | None = None
    sex: str | None = None
    injected_dose_bq: float | None = None
    half_life_s: float | None = None
    uptake_min: float | None = None
    reference: str | None = None
    decay_factor_ref: float | None = None
    lbm_kg: float | None = None
    sul_ratio: float | None = None          # SUL = SUVbw * sul_ratio (LBM / weight)
    philips_crosscheck_ratio: float | None = None

    @property
    def quantitative(self) -> bool:
        return self.slice_factors is not None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        sf = d.pop("slice_factors")
        if sf:
            arr = np.asarray(sf, dtype=float)
            d["factor_median"] = float(np.median(arr))
            d["factor_min"] = float(arr.min())
            d["factor_max"] = float(arr.max())
        else:
            d["factor_median"] = d["factor_min"] = d["factor_max"] = None
        d["quantitative"] = self.quantitative
        return d


def _elapsed_s(ref: timedelta, inj: timedelta) -> float:
    """Seconds from injection to reference time of day, handling a midnight crossing."""
    dt = (ref - inj).total_seconds()
    if dt < -12 * 3600:
        dt += 86400.0
    return dt


def _scan_reference_time(meta: PetQuantMeta) -> tuple[timedelta | None, str]:
    """Reference time for ``DecayCorrection = START`` series."""
    st, acq = meta.series_time, meta.acquisition_time
    if st is not None and (acq is None or st <= acq + timedelta(seconds=1)):
        return st, "series_time"
    # Series time later than the acquisition: the series was post-processed.
    if meta.is_ge and meta.ge_scan_time is not None:
        return meta.ge_scan_time, "ge_private_scan_time"
    if acq is not None:
        return acq, "earliest_acquisition_time"
    return st, "series_time"


def compute_suv(meta: PetQuantMeta, *, weight_fallback_kg: float | None = None,
                height_fallback_m: float | None = None, sex_fallback: str | None = None,
                dose_reference_mbq: float | None = None) -> SuvResult:
    """Derive per-slice SUVbw factors for a PET series.

    Parameters
    ----------
    meta:
        Series metadata from :meth:`PetQuantMeta.from_datasets`.
    weight_fallback_kg:
        Body weight from an external source (e.g. the PET technical case-report
        form), used only when the DICOM weight is missing or implausible; the
        result is then flagged ``weight_from_form``.
    height_fallback_m, sex_fallback:
        External height/sex used for SUL when DICOM values are missing.
    dose_reference_mbq:
        Independently recorded injected activity (MBq).  When the DICOM dose is
        numerically in the MBq range (a known exporter quirk) and agrees with
        this reference within 20 %, it is rescaled to Bq and flagged
        ``dose_mbq_rescaled``; without such confirmation the dose is treated as
        implausible and SUV is not recomputed.
    """
    flags: list[str] = []
    mode = classify_units(meta)
    n = len(meta.slices)

    weight = meta.weight_kg
    weight_source = "dicom"
    if weight is None or not (WEIGHT_RANGE_KG[0] <= weight <= WEIGHT_RANGE_KG[1]):
        flags.append("dicom_weight_missing" if not weight else "dicom_weight_implausible")
        if weight_fallback_kg is not None and WEIGHT_RANGE_KG[0] <= weight_fallback_kg <= WEIGHT_RANGE_KG[1]:
            weight, weight_source = float(weight_fallback_kg), "form"
            flags.append("weight_from_form")
        else:
            weight, weight_source = None, None
    height = meta.height_m or normalise_height_m(height_fallback_m)
    sex = meta.sex or normalise_sex(sex_fallback)

    res = SuvResult(mode=mode, slice_factors=None, flags=flags, weight_kg=weight,
                    weight_source=weight_source, height_m=height, sex=sex,
                    injected_dose_bq=meta.injected_dose_bq, half_life_s=meta.half_life_s)

    if "ATTN" not in meta.corrected_image and meta.corrected_image:
        flags.append("corrected_image_lacks_attn")

    # Timing (always evaluated when possible; used for QC even for native SUV).
    inj = meta.injection_time
    ref, ref_name = _scan_reference_time(meta)
    if inj is not None and ref is not None:
        uptake = _elapsed_s(ref, inj) / 60.0
        if not (UPTAKE_HARD_LIMIT_MIN[0] <= uptake <= UPTAKE_HARD_LIMIT_MIN[1]):
            # Try the other candidate reference times before declaring the timing inconsistent.
            for alt, alt_name in ((meta.series_time, "series_time"), (meta.acquisition_time, "earliest_acquisition_time"),
                                  (meta.ge_scan_time, "ge_private_scan_time")):
                if alt is None or alt_name == ref_name:
                    continue
                u = _elapsed_s(alt, inj) / 60.0
                if UPTAKE_HARD_LIMIT_MIN[0] <= u <= UPTAKE_HARD_LIMIT_MIN[1]:
                    ref, ref_name, uptake = alt, alt_name, u
                    flags.append(f"reference_time_fallback:{alt_name}")
                    break
        res.uptake_min = uptake
        if not (UPTAKE_PLAUSIBLE_MIN[0] <= res.uptake_min <= UPTAKE_PLAUSIBLE_MIN[1]):
            flags.append("uptake_time_out_of_range")
    else:
        flags.append("timing_missing")

    if mode == MODE_NONE:
        flags.append(f"units_not_quantitative:{meta.units}")
        return res

    if mode == MODE_NATIVE:
        res.slice_factors = [1.0] * n
        res.reference = "stored_suv"
        _attach_sul(res)
        return res

    # Modes that need dose / time / weight.
    dose = meta.injected_dose_bq
    if dose is not None and not (DOSE_RANGE_BQ[0] <= dose <= DOSE_RANGE_BQ[1]) \
            and DOSE_RANGE_BQ[0] <= dose * 1e6 <= DOSE_RANGE_BQ[1] and dose_reference_mbq:
        if abs(dose / dose_reference_mbq - 1.0) <= DOSE_MBQ_CONFIRM_TOLERANCE:
            dose = dose * 1e6
            flags.append("dose_mbq_rescaled")
        else:
            flags.append("dose_mbq_unconfirmed")
    res.injected_dose_bq = dose
    dose_ok = dose is not None and DOSE_RANGE_BQ[0] <= dose <= DOSE_RANGE_BQ[1]
    if dose is None:
        flags.append("dose_missing")
    elif not dose_ok:
        flags.append("dose_implausible")
    half_life = meta.half_life_s
    if half_life is None:
        half_life = F18_HALF_LIFE_S
        flags.append("half_life_missing_assumed_f18")
    elif abs(half_life / F18_HALF_LIFE_S - 1.0) > HALF_LIFE_TOLERANCE:
        flags.append("half_life_not_f18")
    res.half_life_s = half_life
    timing_ok = res.uptake_min is not None and UPTAKE_HARD_LIMIT_MIN[0] <= res.uptake_min <= UPTAKE_HARD_LIMIT_MIN[1]
    if res.uptake_min is not None and not timing_ok:
        flags.append("timing_inconsistent")

    if mode == MODE_PHILIPS_SUV:
        factors = [s.philips_suv_factor if (s.philips_suv_factor or 0) > 0 else None for s in meta.slices]
        if any(f is None for f in factors):
            flags.append("philips_suv_factor_incomplete")
            return res
        res.slice_factors = [float(f) for f in factors]  # type: ignore[arg-type]
        res.reference = "philips_private_7053_1000"
        # Cross-check with the activity-concentration factor and the standard formula.
        if meta.has_philips_bqml_factor and dose_ok and weight and timing_ok:
            recomputed = _bqml_factors(meta, weight, half_life, inj, ref, bqml_scale=True, dose=dose)
            if recomputed is not None:
                ratio = float(np.median(np.asarray(res.slice_factors) / np.asarray(recomputed)))
                res.philips_crosscheck_ratio = ratio
                if abs(ratio - 1.0) > PHILIPS_CROSSCHECK_TOLERANCE:
                    flags.append("philips_suv_factor_disagrees")
        _attach_sul(res)
        return res

    # MODE_COMPUTED or MODE_PHILIPS_BQML: recompute from Bq/mL.
    if not dose_ok or weight is None or not timing_ok or inj is None or ref is None:
        flags.append("suv_not_recomputed_metadata_incomplete")
        return res
    factors = _bqml_factors(meta, weight, half_life, inj, ref, bqml_scale=(mode == MODE_PHILIPS_BQML), dose=dose)
    if factors is None:
        flags.append("suv_not_recomputed_metadata_incomplete")
        return res
    res.slice_factors = factors
    dc = (meta.decay_correction or "").upper()
    res.reference = {"START": f"decay_to_{ref_name}", "ADMIN": "decay_to_injection",
                     "NONE": "per_slice_acquisition_time"}.get(dc, f"decay_to_{ref_name}")
    if dc not in ("START", "ADMIN", "NONE"):
        flags.append(f"decay_correction_unknown:{meta.decay_correction}")
    res.decay_factor_ref = decay_factor(_elapsed_s(ref, inj), half_life)
    _attach_sul(res)
    return res


def _bqml_factors(meta: PetQuantMeta, weight_kg: float, half_life: float, inj: timedelta,
                  ref: timedelta, *, bqml_scale: bool, dose: float | None) -> list[float] | None:
    """Per-slice factors converting rescaled values (optionally scaled to Bq/mL) to SUVbw."""
    if dose is None:
        return None
    dc = (meta.decay_correction or "START").upper()
    out: list[float] = []
    for s in meta.slices:
        if dc == "ADMIN":
            elapsed = 0.0
        elif dc == "NONE":
            t = s.acquisition_time or ref
            elapsed = _elapsed_s(t, inj)
        else:
            elapsed = _elapsed_s(ref, inj)
        decayed = dose * decay_factor(elapsed, half_life)
        f = weight_kg * 1000.0 / decayed
        if bqml_scale:
            if s.philips_bqml_factor is None or s.philips_bqml_factor <= 0:
                return None
            f *= s.philips_bqml_factor
        out.append(f)
    return out


def _attach_sul(res: SuvResult) -> None:
    if res.weight_kg is None:
        return
    lbm = lean_body_mass_kg(res.weight_kg, res.height_m, res.sex) if res.height_m and res.sex else None
    if lbm is None:
        res.flags.append("sul_unavailable")
        return
    res.lbm_kg = lbm
    res.sul_ratio = lbm / res.weight_kg


# --------------------------------------------------------------------------- sanity
SUV_P999_RANGE = (1.0, 100.0)
SUV_BODY_MEDIAN_RANGE = (0.15, 3.0)


def suv_sanity(suv: np.ndarray, body_mask: np.ndarray | None = None) -> tuple[dict[str, float], list[str]]:
    """Intensity statistics of an SUV volume within the body and plausibility flags.

    The body is ``body_mask`` when given, otherwise voxels with SUV > 0.1.  A
    background proxy (median of the body voxels between the 25th and 75th
    percentile) approximates soft-tissue background uptake.
    """
    flags: list[str] = []
    arr = np.asarray(suv, dtype=np.float32)
    if body_mask is not None and body_mask.shape == arr.shape and body_mask.any():
        vals = arr[body_mask.astype(bool)]
    else:
        vals = arr[arr > 0.1]
    stats: dict[str, float] = {}
    if vals.size < 1000:
        flags.append("suv_body_too_small")
        stats["n_body_voxels"] = float(vals.size)
        return stats, flags
    q = np.percentile(vals, [5, 25, 50, 75, 95, 99, 99.9])
    stats = {
        "n_body_voxels": float(vals.size),
        "p05": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]),
        "p95": float(q[4]), "p99": float(q[5]), "p999": float(q[6]),
        "max": float(vals.max()), "mean": float(vals.mean()),
        "min_image": float(arr.min()),
    }
    if not (SUV_P999_RANGE[0] <= stats["p999"] <= SUV_P999_RANGE[1]):
        flags.append("suv_p999_implausible")
    if not (SUV_BODY_MEDIAN_RANGE[0] <= stats["p50"] <= SUV_BODY_MEDIAN_RANGE[1]):
        flags.append("suv_body_median_implausible")
    if stats["min_image"] < -1.0:
        flags.append("suv_negative_values")
    return stats, flags


def merge_flags(*groups: Iterable[str]) -> list[str]:
    """Order-preserving union of flag lists."""
    seen: dict[str, None] = {}
    for g in groups:
        for f in g:
            if f:
                seen.setdefault(f, None)
    return list(seen)
