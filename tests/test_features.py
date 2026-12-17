"""Tests for lmdsurv.features on synthetic volumes and tables."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from lmdsurv.config import Paths, patient_id_from_case
from lmdsurv.features import biomarkers as bm
from lmdsurv.features import (
    load_scan_intervals,
    perturb_labels,
    relabel_instances,
    scanner_label,
)
from lmdsurv.features import organ_context as oc


# --------------------------------------------------------------------------- helpers
def _write(arr: np.ndarray, path: Path, spacing=(4.0, 4.0, 4.0), dtype=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(arr if dtype is None else arr.astype(dtype))
    img.SetSpacing(spacing)
    sitk.WriteImage(img, str(path))


def _ball(shape, centre, radius) -> np.ndarray:
    zz, yy, xx = np.indices(shape)
    return (zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2 <= radius ** 2


def _make_visit(paths: Paths, pid: str, visit: str, rng: np.random.Generator, lesion: bool,
                day: float, scanner: str) -> None:
    shape = (32, 40, 40)
    suv = rng.normal(1.0, 0.1, shape).astype(np.float32)
    lab = np.zeros(shape, np.int16)
    left = np.zeros(shape, np.uint8)
    right = np.zeros(shape, np.uint8)
    left[4:28, 8:32, 24:36] = 1
    right[4:28, 8:32, 4:16] = 1
    heart = np.zeros(shape, np.uint8)
    heart[10:20, 24:34, 17:23] = 1
    med = np.zeros(shape, np.uint8)
    med[4:10, 14:24, 17:23] = 1
    body = np.zeros(shape, np.uint8)
    body[1:31, 2:38, 2:38] = 1
    if lesion:
        b = _ball(shape, (14, 18, 28), 4)
        suv[b] += 8.0 + rng.normal(0, 0.5, b.sum())
        lab[b] = 1
        b2 = _ball(shape, (22, 20, 10), 2)
        suv[b2] += 4.0
        lab[b2] = 2
    ct = rng.normal(-800, 30, shape).astype(np.float32)
    ct[lab > 0] = 30 + rng.normal(0, 10, (lab > 0).sum())
    vdir = paths.nifti / pid / visit
    _write(suv, vdir / "pet_suv.nii.gz")
    _write(ct, vdir / "ct_on_pet.nii.gz")
    _write(ct, vdir / "ct.nii.gz")
    (vdir / "meta.json").write_text(json.dumps({"pet": {"Manufacturer": "ACME", "ManufacturerModelName": scanner},
                                                "study_day": day}))
    mdir = paths.masks / pid / visit
    _write(lab, mdir / "lesions.nii.gz", dtype=np.int16)
    primary_side = "left" if lesion else None
    (mdir / "segmentation.json").write_text(json.dumps(
        {"status": "ok", "patient_level": {"primary_side": primary_side}}))
    for name, m in (("lung_left", left), ("lung_right", right), ("heart", heart),
                    ("mediastinum", med), ("body", body)):
        _write(m, mdir / f"{name}.nii.gz", dtype=np.uint8)


# --------------------------------------------------------------------------- biomarkers
def test_sphere_kernel_is_one_ml():
    k = bm.sphere_kernel((1.0, 1.0, 1.0))
    assert abs(k.sum() / 1000.0 - 1.0) < 0.03
    assert math.isclose(bm.PEAK_SPHERE_RADIUS_MM, 6.2035, rel_tol=1e-3)


def test_suv_peak_uniform_and_hotspot():
    suv = np.full((30, 30, 30), 3.0, np.float32)
    mask = _ball(suv.shape, (15, 15, 15), 6)
    assert bm.suv_peak(suv, mask, (2.0, 2.0, 2.0)) == pytest.approx(3.0)
    suv[15, 15, 15] = 100.0
    peak = bm.suv_peak(suv, mask, (2.0, 2.0, 2.0))
    assert 3.0 < peak < 100.0  # single hot voxel is averaged over the sphere
    assert bm.suv_peak(suv, np.zeros_like(mask), (2.0, 2.0, 2.0)) == 0.0


def test_visit_biomarkers_values_and_empty():
    suv = np.ones((20, 20, 20), np.float32)
    lab = np.zeros(suv.shape, np.int32)
    lab[2:6, 2:6, 2:6] = 1
    suv[2:6, 2:6, 2:6] = 5.0
    lab[10:12, 10:12, 10:12] = 2
    suv[10:12, 10:12, 10:12] = 2.0
    agg, les = bm.compute_visit_biomarkers(suv, lab, (2.0, 2.0, 2.0))
    assert agg["lesion_count"] == 2
    assert agg["mtv_sum"] == pytest.approx(64 * 0.008 + 8 * 0.008)
    assert agg["tlg_sum"] == pytest.approx(64 * 0.008 * 5 + 8 * 0.008 * 2)
    assert agg["suvmax_max"] == 5.0
    assert agg["suvmean_union"] == pytest.approx(agg["tlg_sum"] / agg["mtv_sum"])
    assert set(les["lesion_label"]) == {1, 2}
    empty, les0 = bm.compute_visit_biomarkers(suv, np.zeros_like(lab), (2.0, 2.0, 2.0))
    assert all(v == 0.0 for v in empty.values()) and les0.empty


def test_relabel_and_perturb():
    b = np.zeros((12, 12, 12), np.int32)
    b[1:4, 1:4, 1:4] = 1
    b[7:11, 7:11, 7:11] = 1
    inst = relabel_instances(b)
    assert inst.max() == 2
    er = perturb_labels(inst, "erode")
    di = perturb_labels(inst, "dilate")
    assert (er > 0).sum() < (inst > 0).sum() < (di > 0).sum()
    assert set(np.unique(di)) == {0, 1, 2}
    assert (perturb_labels(inst, "none") == inst).all()


def test_longitudinal_change_and_response():
    pre = pd.DataFrame({"mtv_sum": [10.0, np.nan, 4.0], "suvpeak_max": [10.0, 5.0, 4.0],
                        "lesion_count": [1.0, 1.0, 1.0], "tlg_sum": [50.0, 5.0, 8.0]},
                       index=["a", "b", "c"])
    post = pd.DataFrame({"mtv_sum": [0.0, 3.0, 6.0], "suvpeak_max": [0.0, 4.5, 8.0],
                         "lesion_count": [0.0, 1.0, 1.0], "tlg_sum": [0.0, 5.0, 20.0]},
                        index=["a", "b", "c"])
    dt = pd.Series({"a": 100.0, "b": 50.0})
    ch = bm.longitudinal_change(pre, post, dt, ["mtv_sum"])
    assert ch.loc["a", "delta_mtv_sum"] == -10.0
    assert ch.loc["a", "rate_mtv_sum"] == pytest.approx(-0.1)
    assert ch.loc["a", "pct_mtv_sum"] == pytest.approx(-100.0, rel=1e-6)
    assert np.isnan(ch.loc["b", "pct_mtv_sum"])
    assert np.isnan(ch.loc["c", "rate_mtv_sum"])
    lab = bm.response_label(pre, post)
    assert lab["a"] == "complete" and lab["b"] == "stable" and lab["c"] == "progressive"
    rbi = bm.residual_burden_index(pre["tlg_sum"], post["tlg_sum"])
    assert rbi["a"] == 0.0 and rbi["c"] > 1.0


# --------------------------------------------------------------------------- organ context
def test_organ_context_and_laterality():
    shape = (10, 10, 20)
    suv = np.ones(shape, np.float32)
    left = np.zeros(shape, np.uint8)
    left[:, :, 12:18] = 1
    right = np.zeros(shape, np.uint8)
    right[:, :, 2:8] = 1
    suv[:, :, 2:8] = 3.0
    lesions = np.zeros(shape, np.int32)
    lesions[4:6, 4:6, 13:15] = 1
    suv[4:6, 4:6, 13:15] = 20.0
    row = oc.compute_visit_context(suv, {"lung_left": left, "lung_right": right, "heart": None,
                                         "mediastinum": None}, lesions, (2.0, 2.0, 2.0))
    assert row["lung_left_suvmax"] == 1.0  # lesion voxels excluded
    assert row["lung_right_frac_suv_gt2p5"] == 1.0
    assert row["lung_left_lesion_ml"] > 0 and not row["heart_available"]
    df = pd.DataFrame([{**row, "patient_id": "p", "visit": "pre"}])
    df = oc.assign_laterality(df, {"p": ("left", "pre_primary")})
    assert df.loc[0, "ipsi_side"] == "left" and df.loc[0, "ipsi_rule"] == "pre_primary"
    assert df.loc[0, "lung_contra_suvmean"] == 3.0
    # Patients without a resolved side fall back to the right lung, flagged.
    conv = oc.assign_laterality(df.assign(patient_id="q"), {})
    assert conv.loc[0, "ipsi_side"] == "right" and bool(conv.loc[0, "ipsi_by_convention"])
    assert conv.loc[0, "lung_ipsi_suvmean"] == 3.0
    assert len(oc.CORE_MEASUREMENTS) == 12


# --------------------------------------------------------------------------- end to end
def test_end_to_end_cli(tmp_path):
    paths = Paths(workspace=tmp_path)
    paths.ensure()
    rng = np.random.default_rng(1)
    for i, pid in enumerate([patient_id_from_case(1), patient_id_from_case(2)]):
        _make_visit(paths, pid, "pre", rng, True, 0.0, "S1")
        _make_visit(paths, pid, "post", rng, i == 0, 90.0 + i, "S1")
    bio = bm.extract(paths, workers=2)
    assert len(bio) == 4 and bio["observed"].all()
    post2 = bio[(bio.patient_id == patient_id_from_case(2)) & (bio.visit == "post")].iloc[0]
    assert post2["lesion_count"] == 0 and post2["mtv_sum"] == 0
    assert (bio["scanner"] == "ACME S1").all()
    bm.extract(paths, workers=1, perturb="erode")
    org = oc.extract(paths, workers=2)
    assert len(org) == 4 and (org["ipsi_side"] == "left").all()
    assert set(org["ipsi_rule"]) == {"pre_primary"} and not org["ipsi_by_convention"].any()
    assert load_scan_intervals(paths).to_dict() == {patient_id_from_case(1): 90.0,
                                                    patient_id_from_case(2): 91.0}
    lon = bm.build_longitudinal(paths)
    assert len(lon) == 2 and "organ_delta_lung_ipsi_suvmean" in lon.columns
    r2 = lon.set_index("patient_id").loc[patient_id_from_case(2)]
    assert r2["post_tlg_sum"] == 0 and r2["response_label"] == "complete"
    # Second run is served from cache.
    status = json.loads((paths.status / "features_biomarkers.json").read_text())
    assert status["state"] == "done"
    again = bm.extract(paths, workers=2)
    pd.testing.assert_frame_equal(again, bio)


def test_scanner_label():
    assert scanner_label({"Manufacturer": "GE", "ManufacturerModelName": "Discovery"}) == "GE Discovery"
    assert scanner_label({}) == "unknown"
