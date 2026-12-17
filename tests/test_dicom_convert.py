"""Tests for DICOM audit, visit assignment, SUV quantification and NIfTI conversion."""
from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from lmdsurv.config import PATIENT_PREFIX, Paths, patient_id_from_case
from lmdsurv.data import convert as conv
from lmdsurv.data import dicom_audit as da
from lmdsurv.data import suv as suvmod

PET_SOP = "1.2.840.10008.5.1.4.1.1.128"
CT_SOP = "1.2.840.10008.5.1.4.1.1.2"


# --------------------------------------------------------------------------- synthetic DICOM
def _path_uid() -> str:
    """Keep nested study and series directories below Windows path limits."""
    return generate_uid(prefix=None)


def _base(modality: str, sop: str, study: str, series: str, pid: str, desc: str, z: float, n: int,
          spacing: float, size: int, origin_xy: float, frame: str) -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = sop
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientID = pid
    ds.PatientSex = "M"
    ds.PatientWeight = "70"
    ds.PatientSize = "1.75"
    ds.StudyInstanceUID = study
    ds.SeriesInstanceUID = series
    ds.FrameOfReferenceUID = frame
    ds.SeriesDescription = desc
    ds.StudyDate = ds.SeriesDate = ds.AcquisitionDate = "19600101"
    ds.SeriesTime = "110000"
    ds.AcquisitionTime = "110000"
    ds.Manufacturer = "TESTVENDOR"
    ds.ManufacturerModelName = "MODEL"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.InstanceNumber = n
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [origin_xy, origin_xy, z]
    ds.PixelSpacing = [spacing, spacing]
    ds.SliceThickness = spacing
    ds.Rows = ds.Columns = size
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    return ds


def _disk(size: int, spacing: float, origin_xy: float, radius_mm: float) -> np.ndarray:
    c = origin_xy + spacing * np.arange(size)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return (xx ** 2 + yy ** 2) <= radius_mm ** 2


def write_pet_series(root: Path, pid: str, study: str, *, desc: str = "PET WB", units: str = "BQML",
                     n: int = 20, spacing: float = 4.0, size: int = 32, z0: float = -80.0,
                     background: float = 5000.0, lesion: float = 30000.0, shuffle: bool = True,
                     injection_time: str = "100000", dose: str | None = "370000000", frame: str | None = None,
                     corrected=("DECY", "ATTN"), decay: str = "START") -> tuple[str, Path]:
    series = _path_uid()
    d = root / pid / study / series
    d.mkdir(parents=True)
    origin_xy = -spacing * size / 2
    body = _disk(size, spacing, origin_xy, 40.0)
    hot = _disk(size, spacing, origin_xy, 8.0)
    frame = frame or generate_uid()
    order = list(range(n))
    if shuffle:
        order = list(np.random.default_rng(0).permutation(n))
    for k, i in enumerate(order):
        ds = _base("PT", PET_SOP, study, series, pid, desc, z0 + i * spacing, i + 1, spacing, size, origin_xy, frame)
        ds.PixelRepresentation = 0
        ds.Units = units
        ds.DecayCorrection = decay
        ds.CorrectedImage = list(corrected)
        ds.RescaleSlope = "1.0"
        ds.RescaleIntercept = "0"
        rp = Dataset()
        rp.RadiopharmaceuticalStartTime = injection_time
        if dose is not None:
            rp.RadionuclideTotalDose = dose
        rp.RadionuclideHalfLife = "6586.2"
        rp.Radiopharmaceutical = "Fluorodeoxyglucose"
        ds.RadiopharmaceuticalInformationSequence = [rp]
        img = np.zeros((size, size), np.uint16)
        img[body] = int(background)
        if n // 2 - 2 <= i <= n // 2 + 2:
            img[hot] = int(lesion)
        ds.PixelData = img.tobytes()
        ds.save_as(d / f"{k:05d}.dcm", enforce_file_format=True)
    (d / ".complete").write_text(json.dumps({"ImageCount": n, "Modality": "PT"}))
    return series, d


def write_ct_series(root: Path, pid: str, study: str, *, desc: str = "CT Atten Cor", n: int = 40,
                    spacing: float = 2.0, size: int = 64, z0: float = -80.0, frame: str | None = None,
                    contrast: str | None = None) -> tuple[str, Path]:
    series = _path_uid()
    d = root / pid / study / series
    d.mkdir(parents=True)
    origin_xy = -spacing * size / 2
    body = _disk(size, spacing, origin_xy, 40.0)
    frame = frame or generate_uid()
    for i in range(n):
        ds = _base("CT", CT_SOP, study, series, pid, desc, z0 + i * spacing, i + 1, spacing, size, origin_xy, frame)
        ds.PixelRepresentation = 1
        ds.RescaleSlope = "1"
        ds.RescaleIntercept = "-1024"
        ds.ConvolutionKernel = "B30f"
        ds.KVP = "120"
        if contrast:
            ds.ContrastBolusAgent = contrast
        img = np.full((size, size), 24, np.int16)    # -1000 HU
        img[body] = 1064                              # +40 HU
        ds.PixelData = img.tobytes()
        ds.save_as(d / f"{i:05d}.dcm", enforce_file_format=True)
    (d / ".complete").write_text(json.dumps({"ImageCount": n, "Modality": "CT"}))
    return series, d


def expected_factor(weight=70.0, dose=370e6, uptake_s=3600.0) -> float:
    return weight * 1000.0 / (dose * math.exp(-math.log(2) * uptake_s / 6586.2))


# --------------------------------------------------------------------------- SUV unit tests
def _meta(units="BQML", decay="START", dose=370e6, weight=70.0, inj="100000", series_time="110000",
          n=3, manufacturer="GE MEDICAL SYSTEMS", philips_suv=None, philips_bqml=None, acq=None):
    m = suvmod.PetQuantMeta(manufacturer=manufacturer, units=units, decay_correction=decay,
                            corrected_image=("ATTN", "DECY"), series_time=suvmod.parse_dicom_time(series_time),
                            injection_time=suvmod.parse_dicom_time(inj), injected_dose_bq=dose,
                            half_life_s=6586.2, weight_kg=weight, height_m=1.8, sex="M")
    for i in range(n):
        t = suvmod.parse_dicom_time(acq[i]) if acq else suvmod.parse_dicom_time(series_time)
        m.slices.append(suvmod.PetSliceMeta(acquisition_time=t, philips_suv_factor=philips_suv,
                                            philips_bqml_factor=philips_bqml))
    m.acquisition_time = min(s.acquisition_time for s in m.slices)
    return m


def test_suv_bqml_start():
    r = suvmod.compute_suv(_meta())
    assert r.mode == suvmod.MODE_COMPUTED and r.quantitative
    assert r.slice_factors[0] == pytest.approx(expected_factor(), rel=1e-9)
    assert r.uptake_min == pytest.approx(60.0)
    assert r.sul_ratio is not None and 0.6 < r.sul_ratio < 0.95


def test_suv_decay_none_per_slice_and_admin():
    r = suvmod.compute_suv(_meta(decay="NONE", acq=["110000", "111000", "112000"]))
    f = np.array(r.slice_factors)
    assert f[0] == pytest.approx(expected_factor(uptake_s=3600))
    assert f[2] == pytest.approx(expected_factor(uptake_s=4800))
    assert np.all(np.diff(f) > 0)
    r2 = suvmod.compute_suv(_meta(decay="ADMIN"))
    assert r2.slice_factors[0] == pytest.approx(70000.0 / 370e6)


def test_suv_midnight_crossing():
    r = suvmod.compute_suv(_meta(inj="233000", series_time="003000"))
    assert r.uptake_min == pytest.approx(60.0)
    assert r.quantitative


def test_suv_philips_factor_and_crosscheck():
    bq = 1.5
    expected = expected_factor() * bq
    r = suvmod.compute_suv(_meta(units="CNTS", manufacturer="Philips Medical Systems",
                                 philips_suv=expected, philips_bqml=bq))
    assert r.mode == suvmod.MODE_PHILIPS_SUV
    assert r.philips_crosscheck_ratio == pytest.approx(1.0, rel=1e-6)
    assert "philips_suv_factor_disagrees" not in r.flags
    r2 = suvmod.compute_suv(_meta(units="CNTS", manufacturer="Philips Medical Systems",
                                  philips_suv=expected * 2, philips_bqml=bq))
    assert "philips_suv_factor_disagrees" in r2.flags
    r3 = suvmod.compute_suv(_meta(units="CNTS", manufacturer="Philips Medical Systems", philips_bqml=bq))
    assert r3.mode == suvmod.MODE_PHILIPS_BQML and r3.slice_factors[0] == pytest.approx(expected)


def test_suv_native_and_not_quantitative():
    r = suvmod.compute_suv(_meta(units="GML", dose=None))
    assert r.mode == suvmod.MODE_NATIVE and r.slice_factors == [1.0, 1.0, 1.0]
    for units, manu in (("PROPCPS", "GE MEDICAL SYSTEMS"), ("CNTS", "GE MEDICAL SYSTEMS"), ("CPS", "CPS")):
        r = suvmod.compute_suv(_meta(units=units, manufacturer=manu))
        assert not r.quantitative and r.mode == suvmod.MODE_NONE


def test_suv_missing_metadata_not_recomputed_and_weight_fallback():
    r = suvmod.compute_suv(_meta(dose=None))
    assert not r.quantitative and "dose_missing" in r.flags
    r = suvmod.compute_suv(_meta(dose=5.0))                   # MBq-like value: implausible
    assert not r.quantitative and "dose_implausible" in r.flags
    r = suvmod.compute_suv(_meta(weight=0.0))
    assert not r.quantitative and "dicom_weight_missing" in r.flags
    r = suvmod.compute_suv(_meta(weight=0.0), weight_fallback_kg=70.0)
    assert r.quantitative and r.weight_source == "form" and "weight_from_form" in r.flags
    assert r.slice_factors[0] == pytest.approx(expected_factor())
    r = suvmod.compute_suv(_meta(inj="020000"))               # 9 h uptake: inconsistent timing
    assert not r.quantitative and "timing_inconsistent" in r.flags
    # Dose recorded in MBq: accepted only when an independent record confirms it.
    r = suvmod.compute_suv(_meta(dose=370.0), dose_reference_mbq=375.0)
    assert r.quantitative and "dose_mbq_rescaled" in r.flags
    assert r.slice_factors[0] == pytest.approx(expected_factor())
    r = suvmod.compute_suv(_meta(dose=370.0), dose_reference_mbq=600.0)
    assert not r.quantitative and "dose_mbq_unconfirmed" in r.flags


def test_suv_reference_time_fallback():
    m = _meta(series_time="110000")
    m.series_time = suvmod.parse_dicom_time("235900")   # post-processing time stamp, later than the scan
    m.acquisition_time = suvmod.parse_dicom_time("110000")
    r = suvmod.compute_suv(m)
    assert r.quantitative and r.uptake_min == pytest.approx(60.0)


def test_lean_body_mass_and_parsers():
    lbm = suvmod.lean_body_mass_kg(80.0, 1.8, "M")
    assert lbm == pytest.approx(9270 * 80 / (6680 + 216 * 80 / 1.8 ** 2))
    assert suvmod.lean_body_mass_kg(60.0, 1.6, "F") == pytest.approx(9270 * 60 / (8780 + 244 * 60 / 1.6 ** 2))
    assert suvmod.lean_body_mass_kg(60.0, 1.6, "O") is None
    assert suvmod.normalise_height_m(175) == pytest.approx(1.75)
    assert suvmod.parse_dicom_time("101530.5") == timedelta(hours=10, minutes=15, seconds=30.5)
    assert suvmod.parse_dicom_datetime_time("19600101101420.00") == timedelta(hours=10, minutes=14, seconds=20)


def test_suv_sanity_flags():
    rng = np.random.default_rng(0)
    vol = rng.gamma(4.0, 0.25, size=(20, 40, 40)).astype(np.float32)
    stats, flags = suvmod.suv_sanity(vol)
    assert not flags and 1.0 < stats["p999"] < 100
    stats, flags = suvmod.suv_sanity(vol * 500)
    assert "suv_p999_implausible" in flags


# --------------------------------------------------------------------------- classification
@pytest.mark.parametrize("desc,expected", [
    ("PET WB", "AC"), ("PET WB-uncorrected", "NAC"), ("PET NAC OSEM", "NAC"), ("No AC Recon", "NAC"),
    ("WBNAC.img: Body-noattn", "NAC"), ("WBAC.img: Body-ramla3d-3dac-s", "AC"), ("nac.img: 3D-RAMLA", "NAC"),
    ("WB_3D_NON-AC", "NAC"), ("PET NOAC WB", "NAC"), ("PET Attenuation Correction Recon", "AC"),
    ("ctac.img: LOR-RAMLA", "AC"), ("MIP", "REFORMAT"), ("CORONAL TOMO", "REFORMAT"), ("PET AC", "AC"),
])
def test_classify_pet(desc, expected):
    cls, _ = da.classify_pet(desc, ["ORIGINAL", "PRIMARY"], ["ATTN", "DECY"], "BQML", PET_SOP, True)
    assert cls == expected


def test_classify_ct():
    assert da.classify_ct("CT Atten Cor Head In", ["ORIGINAL", "PRIMARY", "AXIAL"], CT_SOP, True, 200) == "AXIAL"
    assert da.classify_ct("Topogram  1.0  T20s", ["ORIGINAL", "PRIMARY", "LOCALIZER"], CT_SOP, False, 1) == "LOCALIZER"
    assert da.classify_ct("CORONAL CHEST", ["DERIVED", "SECONDARY"], CT_SOP, False, 80) == "REFORMAT"
    assert da.ct_has_contrast("CHEST", "OMNI 300") and not da.ct_has_contrast("CT WB", "NONE")
    assert da.ct_is_sharp("AXIAL LUNG", "B70f") and not da.ct_is_sharp("CT WB 5.0", "B30s")


# --------------------------------------------------------------------------- visit assignment
def test_visit_day_matching():
    fv = [da.FormVisit(1, "pre", 0.0, 70, 175, 370, 1000, 1100), da.FormVisit(1, "post", 150.0, 70, 175, 370, 900, 1000)]
    shift, mapping, flags = da.match_form_days([-30.0, 24.0, 174.0, 400.0], fv, [24.0, 23.0, 0.0])
    assert shift == 24.0 and mapping == {"pre": 24.0, "post": 174.0} and not flags
    assert da.heuristic_visit_days([10.0, 64.0, 112.0]) == {"pre": 10.0, "post": 112.0}
    assert da.heuristic_visit_days([5.0]) == {"pre": 5.0}
    # A form-anchored post visit without matching pre day: pre completed from the PET days.
    fv_post = [da.FormVisit(2, "post", 139.0, None, None, None, None, None)]
    idx = pd.DataFrame({"patient_id": f"{PATIENT_PREFIX}2", "study_uid": ["s1", "s2"], "series_uid": ["a", "b"],
                        "modality": "PT", "index_description": "PET", "index_image_count": 1,
                        "study_description": "", "index_manufacturer": ""})
    man = pd.DataFrame({"patient_id": f"{PATIENT_PREFIX}2", "study_uid": ["s1", "s2"], "series_uid": ["a", "b"],
                        "offset_days": [-42.0, 139.0], "manifest_sex": "M", "manifest_study_description": ""})
    v = da.build_visits(pd.DataFrame(), idx, man, fv_post, finished=True)
    assert list(v["visit"]) == ["pre", "post"] and list(v["visit_source"]) == ["heuristic", "form"]
    assert "pre_day_by_heuristic" in v["qc_flags"].iloc[0]
    v = da.build_visits(pd.DataFrame(), idx, man, fv_post, finished=True, not_done_by_case={2: {"pre"}})
    assert list(v["visit"]) == ["post"]
    days = {i: [24.0, 24.0 + 150 + i] for i in range(1, 11)}
    forms = [da.FormVisit(i, tp, d, None, None, None, None, None)
             for i in range(1, 11) for tp, d in (("pre", 0.0), ("post", 150.0 + i))]
    assert da.estimate_form_shift_modes(days, forms)[0] == 24.0


# --------------------------------------------------------------------------- end to end
@pytest.fixture()
def workspace(tmp_path: Path) -> tuple[Paths, dict]:
    paths = Paths(workspace=tmp_path)
    paths.ensure()
    dicom = paths.dicom
    pid = patient_id_from_case(901)
    st_pre, st_post = _path_uid(), _path_uid()
    frame_pre = generate_uid()
    pet_pre, _ = write_pet_series(dicom, pid, st_pre, frame=frame_pre)
    nac_pre, _ = write_pet_series(dicom, pid, st_pre, desc="PET WB-uncorrected", units="PROPCPS",
                                  corrected=("DECY",))
    ct_pre, _ = write_ct_series(dicom, pid, st_pre, frame=frame_pre)
    ct_diag, _ = write_ct_series(dicom, pid, st_pre, desc="CHEST LUNG", n=10, contrast="OMNI 300")
    pet_post, _ = write_pet_series(dicom, pid, st_post, desc="WBAC: Body-ramla3d-3dac-s", dose=None,
                                   units="GML", background=1.0, lesion=6.0)
    series = []
    for uid, st, mod, desc, n in ((pet_pre, st_pre, "PT", "PET WB", 20),
                                  (nac_pre, st_pre, "PT", "PET WB-uncorrected", 20),
                                  (ct_pre, st_pre, "CT", "CT Atten Cor", 40),
                                  (ct_diag, st_pre, "CT", "CHEST LUNG", 10),
                                  (pet_post, st_post, "PT", "WBAC", 20)):
        series.append({"SeriesInstanceUID": uid, "StudyInstanceUID": st, "Modality": mod, "PatientID": pid,
                       "SeriesDescription": desc, "ImageCount": n, "StudyDesc": "PET/CT"})
    paths.series_index.parent.mkdir(parents=True, exist_ok=True)
    paths.series_index.write_text(json.dumps(series))
    man = pd.DataFrame({
        "Patient ID": pid, "Study Instance UID": [s["StudyInstanceUID"] for s in series],
        "Series Instance UID": [s["SeriesInstanceUID"] for s in series], "Patient Sex": "M",
        "Study Description": "PET/CT",
        "Longitudinal Temporal Offset From Event": ["'24.0" if s["StudyInstanceUID"] == st_pre else 190.0
                                                     for s in series],
    })
    paths.manifest_digest.parent.mkdir(parents=True, exist_ok=True)
    man.to_excel(paths.manifest_digest, index=False)
    paths.forms_sample.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"cn": [901, 901], "tae1": [1, 2], "tae3": [2, 2], "TAe7d": [0, 166], "tae15": [70.5, 66.0],
                  "tae16": [175, 175], "tae18": [10.0, 10.0], "tae20": [1000, 1000], "tae38": [1100, 1100]}
                 ).to_csv(paths.forms_sample / "TA.csv", index=False)
    paths.download_state.write_text(json.dumps({"status": "complete"}))
    return paths, {"pid": pid, "pet_pre": pet_pre, "ct_pre": ct_pre, "pet_post": pet_post, "ct_diag": ct_diag}


def test_end_to_end(workspace):
    paths, ids = workspace
    index = da.load_series_index(paths.series_index)
    audit = da.run_series_audit(paths, index, workers=2)
    assert len(audit) == 5
    a = audit.set_index("series_uid")
    assert a.loc[ids["pet_pre"], "usable"] and a.loc[ids["pet_pre"], "n_slices"] == 20
    assert a.loc[ids["pet_pre"], "slice_spacing"] == pytest.approx(4.0)
    assert a.loc[ids["pet_pre"], "uptake_min"] == pytest.approx(60.0)
    assert a.loc[ids["ct_diag"], "has_contrast"]
    # Re-running audits nothing new.
    audit2 = da.run_series_audit(paths, index, workers=2)
    assert len(audit2) == 5 and audit2["audited_at"].max() == audit["audited_at"].max()

    visits = da.run_visit_assignment(paths, audit2, index)
    assert list(visits["visit"]) == ["pre", "post"]
    pre = visits.iloc[0]
    assert pre["pet_series_uid"] == ids["pet_pre"] and pre["ct_series_uid"] == ids["ct_pre"]
    assert pre["visit_source"] == "form" and pre["form_shift_days"] == 24.0 and pre["ready"]
    post = visits.iloc[1]
    assert post["pet_series_uid"] == ids["pet_post"] and post["interval_days"] == 166.0
    assert pd.isna(post["ct_series_uid"]) and "no_ct" in post["qc_flags"]

    summary = conv.run_conversion(paths, workers=2)
    assert summary["status"] == {"ok": 2}
    out = paths.nifti / ids["pid"] / "pre"
    pet = sitk.ReadImage(str(out / "pet_suv.nii.gz"))
    ct = sitk.ReadImage(str(out / "ct.nii.gz"))
    ctp = sitk.ReadImage(str(out / "ct_on_pet.nii.gz"))
    assert pet.GetSpacing() == pytest.approx((4.0, 4.0, 4.0))
    assert pet.GetOrigin() == pytest.approx((-64.0, -64.0, -80.0))
    assert ct.GetPixelID() == sitk.sitkInt16 and ct.GetSize() == (64, 64, 40)
    assert ctp.GetSize() == pet.GetSize() and ctp.GetOrigin() == pytest.approx(pet.GetOrigin())
    arr = sitk.GetArrayFromImage(pet)
    f = expected_factor()
    assert arr[0, 16, 16] == pytest.approx(5000 * f, rel=1e-5)
    assert arr[10, 16, 16] == pytest.approx(30000 * f, rel=1e-5)
    ctarr = sitk.GetArrayFromImage(ctp)
    assert ctarr[5, 16, 16] == pytest.approx(40.0, abs=1.0)
    assert ctarr[5, 0, 0] == pytest.approx(-1000.0, abs=5.0)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["status"] == "ok" and meta["suv"]["mode"] == suvmod.MODE_COMPUTED
    assert meta["pet_ct_alignment"]["body_dice"] > 0.8
    assert meta["form_crosscheck"]["dose_rel_diff"] == pytest.approx(0.0)
    post_meta = json.loads((paths.nifti / ids["pid"] / "post" / "meta.json").read_text())
    assert post_meta["suv"]["mode"] == suvmod.MODE_NATIVE and post_meta["status"] == "ok"
    # Idempotent: nothing is converted again; outputs of unknown visits are removed.
    mtime = (out / "meta.json").stat().st_mtime
    stale = paths.nifti / patient_id_from_case(999) / "pre"
    stale.mkdir(parents=True)
    (stale / "meta.json").write_text("{}")
    conv.run_conversion(paths, workers=2)
    assert (out / "meta.json").stat().st_mtime == mtime
    assert not stale.exists()
    idx = pd.read_parquet(paths.derived / "nifti_index.parquet")
    assert set(idx["status"]) == {"ok"} and len(idx) == 2
    st = json.loads((paths.status / "convert.json").read_text())
    assert st["state"] == "done"


def test_read_volume_nonuniform(tmp_path: Path):
    pid, study = "P", _path_uid()
    _, d = write_pet_series(tmp_path, pid, study, n=12, shuffle=True)
    # Drop one slice to create a gap.
    files = sorted(d.glob("*.dcm"), key=lambda p: float(pydicom.dcmread(p, stop_before_pixels=True)
                                                         .ImagePositionPatient[2]))
    files[5].unlink()
    vol = conv.read_volume(d, modality="PT")
    assert vol.array.shape[0] == 12 and any("resampled_to_uniform_z" in f for f in vol.flags)
    assert vol.spacing[2] == pytest.approx(4.0)


# --------------------------------------------------------------------------- Philips private SUV factor
PHILIPS_SUV_FACTOR = 2.0e-4          # (7053,1000): SUVbw per rescaled count
PHILIPS_SLOPES = (1.0, 1.25, 1.921113, 3.780686)   # per-slice RescaleSlope as written by Allegro/Guardian systems


def _philips_series(root: Path, *, units: str = "CNTS", manufacturer: str = "Philips Medical Systems",
                    counts_bg: float = 5000.0, counts_hot: float = 30000.0) -> tuple[str, Path]:
    """Philips-style CNTS series: varying RescaleSlope per slice, constant (7053,1000), DecayCorrection NONE.

    Stored values are chosen so that the *rescaled* values (stored * slope) are the same on every
    slice; the correct SUV image is therefore independent of the per-slice slope.
    """
    series, d = write_pet_series(root, patient_id_from_case(950), _path_uid(), units=units, decay="NONE",
                                 corrected=("DECY", "RADL", "ATTN", "SCAT", "DTIM", "RAN", "NORM"),
                                 background=counts_bg, lesion=counts_hot, injection_time="100000",
                                 dose="370000000")
    for f in sorted(d.glob("*.dcm")):
        ds = pydicom.dcmread(f)
        i = int(ds.InstanceNumber) - 1
        slope = PHILIPS_SLOPES[i % len(PHILIPS_SLOPES)]
        px = ds.pixel_array.astype(np.float64)
        ds.PixelData = np.rint(px / slope).astype(np.uint16).tobytes()
        ds.RescaleSlope = f"{slope:.6f}"
        ds.Manufacturer = manufacturer
        ds.ManufacturerModelName = "Allegro Body(C)"
        ds.AcquisitionTime = "110000"
        ds.ActualFrameDuration = "120000"
        ds.FrameReferenceTime = "60000"
        ds.private_block(0x7053, "Philips PET Private Group", create=True).add_new(0x00, "DS",
                                                                                   f"{PHILIPS_SUV_FACTOR:.6f}")
        ds.save_as(f, enforce_file_format=True)
    return series, d


def _row(series: str, d: Path) -> dict:
    return {"patient_id": patient_id_from_case(950), "visit": "pre", "pet_series_uid": series,
            "pet_series_dir": str(d), "ct_series_uid": None, "qc_flags": "", "form_weight_kg": 70.0,
            "form_dose_mbq": 370.0}


def test_philips_suv_factor_scaling_regression(tmp_path: Path):
    """SUV = (stored * RescaleSlope + RescaleIntercept) * (7053,1000), with no extra decay or weight step."""
    series, d = _philips_series(tmp_path / "dicom")
    meta = conv.convert_visit(_row(series, d), tmp_path / "nifti")
    assert meta["status"] == "ok", meta.get("error")
    assert meta["suv"]["mode"] == suvmod.MODE_PHILIPS_SUV
    assert meta["suv"]["factor_median"] == pytest.approx(PHILIPS_SUV_FACTOR)
    assert meta["suv"]["decay_factor_ref"] is None
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "nifti" / patient_id_from_case(950) / "pre"
                                                    / "pet_suv.nii.gz")))
    bg = arr[:, 16, 16][[0, 1, 2, 3, 4, 5]]               # slices outside the hot sphere, all four slopes
    # Background SUV = 5000 counts * 2e-4 = 1.0 on every slice regardless of its RescaleSlope (rounding of
    # the stored integers leaves < 0.1 % error); neither doubled nor halved.
    assert bg == pytest.approx(np.full(bg.shape, 1.0), rel=2e-3)
    assert arr.max() == pytest.approx(30000.0 * PHILIPS_SUV_FACTOR, rel=2e-3)
    assert meta["suv_stats_body"]["p50"] == pytest.approx(1.0, rel=2e-3)


def test_philips_factor_not_applied_to_suv_reexport(tmp_path: Path):
    """A re-exported series already in SUV (Units GML) keeps its values even if (7053,1000) survived."""
    series, d = _philips_series(tmp_path / "dicom", units="GML", manufacturer="Philips Medical Systems / MIMvista",
                                counts_bg=1000.0, counts_hot=6000.0)
    for f in sorted(d.glob("*.dcm")):
        ds = pydicom.dcmread(f)
        ds.RescaleSlope = f"{float(ds.RescaleSlope) * 1e-3:.9f}"   # stored * slope = SUV (1.0 / 6.0)
        ds.save_as(f, enforce_file_format=True)
    meta = conv.convert_visit(_row(series, d), tmp_path / "nifti")
    assert meta["status"] == "ok", meta.get("error")
    assert meta["suv"]["mode"] == suvmod.MODE_NATIVE and meta["suv"]["factor_median"] == 1.0
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "nifti" / patient_id_from_case(950) / "pre"
                                                    / "pet_suv.nii.gz")))
    assert arr[:6, 16, 16] == pytest.approx(np.ones(6), rel=2e-3)
    assert arr.max() == pytest.approx(6.0, rel=2e-3)
