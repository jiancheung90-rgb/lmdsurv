"""Region crops and cohort assembly on small synthetic visits and tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from lmdsurv.config import CLINICAL_SLOTS, REGIONS, Paths, patient_id_from_case
from lmdsurv.data import cohort as K
from lmdsurv.data import crops as C

PID_A = patient_id_from_case(1)
PID_B = patient_id_from_case(2)
SMALL = C.CropParams(organ_size=24, lesion_size=16, min_spacing_mm=2.0)


# --------------------------------------------------------------------------- synthetic data
def _image(arr: np.ndarray, spacing, origin, dtype=None) -> sitk.Image:
    img = sitk.GetImageFromArray(arr if dtype is None else arr.astype(dtype))
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


def _ellipsoid(shape, centre_zyx, radii_zyx) -> np.ndarray:
    zz, yy, xx = np.indices(shape)
    return (((zz - centre_zyx[0]) / radii_zyx[0]) ** 2 + ((yy - centre_zyx[1]) / radii_zyx[1]) ** 2
            + ((xx - centre_zyx[2]) / radii_zyx[2]) ** 2) <= 1.0


def make_visit(paths: Paths, pid: str, visit: str, lesions: bool = True, with_ct: bool = True) -> None:
    """PET grid 40 x 32 x 32 (z, y, x) at (3, 4, 4) mm; native CT at 2 mm."""
    shape = (40, 32, 32)
    sp_xyz, origin = (4.0, 4.0, 3.0), (-64.0, -64.0, -60.0)
    body = _ellipsoid(shape, (20, 16, 16), (30, 13, 15))
    # Patient left is +x in LPS, i.e. higher x index.
    lung_right = _ellipsoid(shape, (22, 15, 9), (10, 6, 4))
    lung_left = _ellipsoid(shape, (22, 15, 23), (10, 6, 4))
    heart = _ellipsoid(shape, (15, 14, 17), (4, 4, 4)) & ~lung_left & ~lung_right
    medi = _ellipsoid(shape, (24, 15, 16), (8, 3, 2)) & ~heart
    labels = np.zeros(shape, np.uint16)
    if lesions:
        labels[_ellipsoid(shape, (22, 15, 9), (3, 2, 2))] = 1        # right lung, larger
        labels[_ellipsoid(shape, (24, 15, 23), (1, 1, 1))] = 2       # left lung, small
    suv = np.where(body, 1.0, 0.0).astype(np.float32)
    suv[heart] = 3.0
    suv[labels == 1] = 9.0
    suv[labels == 2] = 6.0
    suv[20, 16, 16] = 80.0  # outlier above the clip
    nd = paths.nifti / pid / visit
    md = paths.masks / pid / visit
    nd.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    pet = _image(suv, sp_xyz, origin)
    sitk.WriteImage(pet, str(nd / "pet_suv.nii.gz"))
    if with_ct:
        hu = np.where(body, 40.0, -1000.0).astype(np.float32)
        hu[lung_left | lung_right] = -850.0
        hu[labels > 0] = 20.0
        ct_pet = _image(hu, sp_xyz, origin)
        sitk.WriteImage(ct_pet, str(nd / "ct_on_pet.nii.gz"))
        ref = sitk.Image([64, 64, 60], sitk.sitkFloat32)
        ref.SetSpacing((2.0, 2.0, 2.0))
        ref.SetOrigin((-65.0, -65.0, -61.5))
        native = sitk.Resample(ct_pet, ref, sitk.Transform(), sitk.sitkNearestNeighbor, -1024.0, sitk.sitkFloat32)
        sitk.WriteImage(native, str(nd / "ct.nii.gz"))
    for name, m in (("lung_left", lung_left), ("lung_right", lung_right), ("heart", heart),
                    ("heart_pet", heart), ("mediastinum", medi), ("body", body),
                    ("lesion_union", labels > 0)):
        sitk.WriteImage(_image(m, sp_xyz, origin, np.uint8), str(md / f"{name}.nii.gz"))
    sitk.WriteImage(_image(labels, sp_xyz, origin), str(md / "lesions.nii.gz"))
    vox_ml = 4 * 4 * 3 / 1000.0
    recs = []
    for lab, side in ((1, "right"), (2, "left")):
        n = int((labels == lab).sum())
        if n:
            v = suv[labels == lab]
            recs.append({"label": lab, "volume_ml": n * vox_ml, "suvmax": float(v.max()),
                         "suvpeak": float(v.max()) - 0.5, "suvmean": float(v.mean()),
                         "tlg": n * vox_ml * float(v.mean()), "laterality": side, "compartment": "lung",
                         "ct_mean_hu": 20.0})
    seg = {"patient_id": pid, "visit": visit, "status": "ok", "organ_source": "synthetic",
           "n_lesions": len(recs), "observed_zero": not recs, "lesions": recs,
           "patient_level": ({"suvmax": 9.0, "suvpeak": 8.5, "suvmean": 8.0, "mtv_ml": 1.0, "tlg": 8.0}
                             if recs else {})}
    (md / "segmentation.json").write_text(json.dumps(seg))


@pytest.fixture()
def workspace(tmp_path: Path) -> Paths:
    paths = Paths(workspace=tmp_path).ensure()
    make_visit(paths, PID_A, "pre")
    make_visit(paths, PID_A, "post", lesions=False)
    make_visit(paths, PID_B, "pre", with_ct=False)
    return paths


# --------------------------------------------------------------------------- geometry
def test_fit_grid_contains_box_and_respects_min_spacing() -> None:
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([10.0, 20.0, 300.0])
    g = C.fit_grid(lo, hi, 64, 2.0, 8.0)
    assert g.spacing == pytest.approx((300 + 16) / 64)
    blo, bhi = g.physical_bounds()
    assert np.all(blo <= lo) and np.all(bhi >= hi)
    small = C.fit_grid(lo, np.array([5.0, 5.0, 5.0]), 48, 2.0, 8.0)
    assert small.spacing == 2.0


def test_mask_bbox_and_physical_extent() -> None:
    m = np.zeros((10, 12, 14), bool)
    m[2:5, 3:7, 4:9] = True
    assert C.mask_bbox(m) == (2, 5, 3, 7, 4, 9)
    assert C.mask_bbox(np.zeros((3, 3, 3), bool)) is None
    img = _image(m.astype(np.uint8), (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    lo, hi = C.bbox_physical(img, C.mask_bbox(m))
    np.testing.assert_allclose(lo, [3.5, 5.0, 4.5])
    np.testing.assert_allclose(hi, [8.5, 13.0, 13.5])


def test_ipsilateral_side_rules() -> None:
    def seg(side, lesions=None):
        return {"patient_level": {"primary_side": side}, "lesions": lesions or []}
    # The recorded primary (largest-TLG) side decides, not the largest-volume lesion.
    big_left = [{"volume_ml": 50, "tlg": 100, "laterality": "left"}]
    assert C.ipsilateral_side(seg("right", big_left), None) == ("right", "pre_primary")
    # A midline or absent pretreatment primary falls back to the post-treatment primary.
    assert C.ipsilateral_side(seg("midline"), seg("left")) == ("left", "post_primary")
    assert C.ipsilateral_side(seg(None), seg("left")) == ("left", "post_primary")
    assert C.ipsilateral_side(None, seg("right")) == ("right", "post_primary")
    # Otherwise the right lung by convention.
    assert C.ipsilateral_side(seg("midline"), seg(None)) == ("right", "convention_right")
    assert C.ipsilateral_side(None, None) == ("right", "convention_right")
    # Records without patient_level derive the primary from the lesion list (largest TLG).
    legacy = {"lesions": [{"tlg": 5, "volume_ml": 40, "laterality": "right"},
                          {"tlg": 9, "volume_ml": 10, "laterality": "left"}]}
    assert C.ipsilateral_side(legacy, None) == ("left", "pre_primary")


def test_crops_and_organ_context_share_laterality(tmp_path) -> None:
    from lmdsurv.features import organ_context as oc
    paths = Paths(workspace=tmp_path)
    for pid, pre, post in (("A", "left", None), ("B", "midline", "right"), ("C", None, None)):
        for visit, side in (("pre", pre), ("post", post)):
            d = paths.masks / pid / visit
            d.mkdir(parents=True)
            (d / "segmentation.json").write_text(json.dumps({"status": "ok", "patient_level": {"primary_side": side}}))
    sides = {pid: C.patient_ipsilateral_side(paths, pid) for pid in "ABC"}
    assert sides == {"A": ("left", "pre_primary"), "B": ("right", "post_primary"), "C": ("right", "convention_right")}
    cols = {f"lung_{s}_{m}": [1.0 if s == "left" else 2.0] * 3 for s in ("left", "right") for m in oc.MEASUREMENTS}
    df = oc.assign_laterality(pd.DataFrame({"patient_id": list("ABC"), "visit": "pre", **cols}), sides)
    assert df["lung_ipsi_suvmean"].tolist() == [1.0, 2.0, 2.0]
    assert df["ipsi_by_convention"].tolist() == [False, False, True]


# --------------------------------------------------------------------------- crops
def test_visit_crops_content(workspace: Paths) -> None:
    files = C.visit_input_files(workspace, PID_A, "pre")
    vd = C.load_visit(files, PID_A, "pre")
    assert vd.ct_source == "native"
    crops = C.build_visit_crops(vd, "right", "largest_pre_lesion", SMALL)
    assert set(crops) == set(REGIONS)
    les = crops["lesion"]
    assert les["pet"].shape == (2, 16, 16, 16) and les["mask"].dtype == np.uint8
    assert bool(les["observed"]) and np.all(les["mask"].reshape(2, -1).sum(1) > 0)
    np.testing.assert_array_equal(les["label"], [1, 2])
    assert les["suvmax"][0] == pytest.approx(9.0) and les["suvpeak"][0] == pytest.approx(8.5)
    clip = float(les["pet_clip_suv"])
    assert clip == pytest.approx(30.0)
    for region in REGIONS[1:]:
        a = crops[region]
        assert a["pet"].shape == (24, 24, 24), region
        assert bool(a["observed"]), region
        assert a["pet"].max() <= clip + 1e-5
        assert a["ct"].min() >= -1000 and a["ct"].max() <= 1000
        assert a["spacing"].shape == (3,) and a["spacing"][0] >= 2.0
    assert "ct_lung" in crops["lung_ipsi"] and crops["lung_ipsi"]["ct_lung"].min() >= -1200
    assert "ct_lung" not in crops["heart"]
    # The ipsilateral (right) lung crop contains the larger lesion's high uptake.
    ipsi, contra = crops["lung_ipsi"], crops["lung_contra"]
    assert ipsi["pet"][ipsi["mask"] > 0].max() > contra["pet"][contra["mask"] > 0].max()
    stats = dict(zip(crops["heart"]["region_stat_names"], crops["heart"]["region_stats"]))
    assert stats["volume_ml"] == pytest.approx(vd.masks["heart"].sum() * 0.048)
    assert stats["suvmean"] == pytest.approx(3.0)
    # The thorax crop is anchored at the body slab of the thoracic organs.
    assert crops["thorax"]["mask"].sum() > crops["lung_ipsi"]["mask"].sum()
    # Uptake in the burden crop sits where the union mask is.
    tb = crops["tumour_burden"]
    assert tb["pet"][tb["mask"] > 0].mean() > 3 * tb["pet"][tb["mask"] == 0].mean()


def test_post_visit_without_lesion_and_missing_ct(workspace: Paths) -> None:
    vd = C.load_visit(C.visit_input_files(workspace, PID_A, "post"), PID_A, "post")
    crops = C.build_visit_crops(vd, "right", "largest_pre_lesion", SMALL)
    assert bool(crops["lesion"]["observed"]) and crops["lesion"]["pet"].shape == (0, 16, 16, 16)
    assert not bool(crops["tumour_burden"]["observed"])
    assert "no_lesion" in list(crops["tumour_burden"]["flags"])
    vd_b = C.load_visit(C.visit_input_files(workspace, PID_B, "pre"), PID_B, "pre")
    assert vd_b.ct_img is None
    crops_b = C.build_visit_crops(vd_b, "right", "largest_pre_lesion", SMALL)
    assert not bool(crops_b["heart"]["ct_available"])
    assert np.all(crops_b["heart"]["ct"] == -1000.0)
    assert np.all(crops_b["lung_ipsi"]["ct_lung"] == -1200.0)


def test_run_is_idempotent_and_readable(workspace: Paths) -> None:
    from lmdsurv.datasets import read_crop

    s1 = C.run(workspace, workers=1, params=SMALL)
    assert s1["visits_ok"] == 3 and s1["processed"] == 3 and not s1["failures"]
    assert s1["post_zero_lesion"] == 1
    for pid, visit in ((PID_A, "pre"), (PID_A, "post"), (PID_B, "pre")):
        d = workspace.crops / pid / visit
        assert all((d / f"{r}.npz").exists() for r in REGIONS)
        man = json.loads((d / "crops.json").read_text())
        assert man["status"] == "ok" and man["ipsi_side"] == "right"
    crop = read_crop(workspace.crops / PID_A / "post" / "lesion.npz")
    assert crop["observed"] and crop["pet"].shape[0] == 0
    crop = read_crop(workspace.crops / PID_A / "post" / "tumour_burden.npz")
    assert not crop["observed"]
    s2 = C.run(workspace, workers=1, params=SMALL)
    assert s2["processed"] == 0
    # A changed input invalidates only that visit.
    seg = workspace.masks / PID_B / "pre" / "segmentation.json"
    seg.write_text(seg.read_text())
    s3 = C.run(workspace, workers=2, params=SMALL)
    assert s3["processed"] == 1 and s3["visits_ok"] == 3
    idx = pd.read_parquet(workspace.derived / "crops_index.parquet")
    assert len(idx) == 3 * len(REGIONS)
    status = json.loads((workspace.status / "crops.json").read_text())
    assert status["state"] == "done" and status["done"] == 3


# --------------------------------------------------------------------------- cohort
def test_resolve_visit_day() -> None:
    assert K.resolve_visit_day(10.0, None, 34.0, 24.0, 24.0) == (10.0, "form", 0.0)
    day, src, diff = K.resolve_visit_day(204.0, None, 117.0, 24.0, 24.0)
    assert (day, src, diff) == (93.0, "imaging_form_disagree", 111.0)
    assert K.resolve_visit_day(None, None, 30.0, None, 24.0)[:2] == (6.0, "imaging_global_shift")
    assert K.resolve_visit_day(None, 5.0, None, None, 24.0)[:2] == (5.0, "form_only")
    assert K.resolve_visit_day(None, None, None, None, 24.0)[1] == "unknown"


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    # cn: 1 primary, 2 no pre PET, 3 pre without CT, 4 OS unknown, 5 no post PET,
    #     6 died before landmark, 7 crops missing, 8 primary (honest broker), 9 primary (hb, no clinical interval)
    cases = list(range(1, 10))
    pid = [patient_id_from_case(c) for c in cases]
    part = ["sample"] * 7 + ["honest_broker"] * 2
    clin = pd.DataFrame({"patient_id": pid, "cn": cases, "partition": part,
                         "pre_pet_day": [-5.0] * 9, "post_pet_day": [160.0] * 9})
    for s in CLINICAL_SLOTS:
        clin[s] = 1.0
        clin[f"{s}_missing"] = 0
    clin["scan_interval_days"] = 165.0
    clin.loc[8, ["scan_interval_days", "scan_interval_days_missing"]] = [np.nan, 1]
    clin.loc[8, "post_pet_day"] = np.nan
    ends = pd.DataFrame({"patient_id": pid, "cn": cases, "partition": part,
                         "os_days": [500.0, 400, 400, np.nan, 300, 100, 600, 700, 800],
                         "os_event": [1, 1, 0, np.nan, 1, 1, 0, 1, 0],
                         "endpoint_resolved": [1, 1, 1, 0, 1, 1, 1, 1, 1]})
    rows, nrows = [], []
    for c, p in zip(cases, pid):
        for visit, off in (("pre", 19.0), ("post", 184.0)):
            if (c == 2 and visit == "pre") or (c == 5 and visit == "post"):
                continue
            rows.append({"patient_id": p, "visit": visit, "pet_series_uid": f"uid{c}{visit}",
                         "offset_days": off, "form_day": None, "form_shift_days": 24.0})
            nrows.append({"patient_id": p, "visit": visit, "status": "ok", "suv_plausible": True,
                          "has_ct": not (c == 3 and visit == "pre")})
    crops = {(p, v): "ok" for p in pid for v in ("pre", "post") if p != pid[6]}
    return clin, ends, pd.DataFrame(rows), pd.DataFrame(nrows), crops


def test_assemble_cohort_flags_and_reasons() -> None:
    clin, ends, visits, nifti, crops = _tables()
    df = K.assemble_cohort(clin, ends, visits, nifti, crops).set_index("cn")
    assert df.loc[1, "primary_cohort"] and df.loc[8, "primary_cohort"] and df.loc[9, "primary_cohort"]
    assert df.loc[1, "landmark_day"] == 160.0 and df.loc[1, "residual_time_days"] == 340.0
    assert df.loc[1, "interval_days"] == 165.0 and df.loc[1, "residual_event"] == 1.0
    assert df.loc[9, "post_day_source"] == "imaging_patient_shift" and df.loc[9, "landmark_day"] == 160.0
    assert df.loc[9, "scan_interval_days"] == 165.0 and df.loc[9, "scan_interval_source"] == "imaging_days"
    expected = {2: ("baseline", "no_pre_pet"), 3: ("baseline", "pre_no_ct"), 4: ("baseline", "os_unknown"),
                5: ("landmark", "no_post_pet"), 6: ("landmark", "died_before_landmark"),
                7: ("primary", "pre_crops_missing")}
    for cn, (stage, reason) in expected.items():
        assert (df.loc[cn, "exclusion_stage"], df.loc[cn, "exclusion_reason"]) == (stage, reason), cn
    assert not df.loc[6, "landmark_eligible"] and df.loc[6, "baseline_eligible"]
    relaxed = K.assemble_cohort(clin, ends, visits, nifti, crops, require_pre_ct=False).set_index("cn")
    assert relaxed.loc[3, "primary_cohort"]


def test_flow_summary() -> None:
    clin, ends, visits, nifti, crops = _tables()
    df = K.assemble_cohort(clin, ends, visits, nifti, crops)
    summary = K.flow_summary(df)
    assert summary["combined"]["n_baseline"] == 6
    assert summary["combined"]["n_landmark"] == 4
    assert summary["combined"]["n_primary"] == 3
    assert summary["hb"]["n_primary"] == 2 and summary["sample"]["n_primary"] == 1
    assert summary["exclusion"]["baseline"] == {"no_pre_pet": 1, "pre_no_ct": 1, "os_unknown": 1}
    assert summary["n_registered"] == 9
    assert summary["combined"]["interval"]["median"] == 165.0


def test_cohort_run_writes_outputs(workspace: Paths) -> None:
    clin, ends, visits, nifti, _ = _tables()
    for name, df in (("clinical", clin), ("endpoints", ends), ("visits", visits), ("nifti_index", nifti)):
        df.to_parquet(workspace.derived / f"{name}.parquet", index=False)
    C.run(workspace, workers=1, params=SMALL)
    summary = K.run(workspace)
    out = pd.read_parquet(workspace.derived / "cohort.parquet")
    assert len(out) == 9 and (workspace.derived / "cohort_flow.json").exists()
    # Only patient 1 has crops for both visits in this workspace.
    assert summary["combined"]["n_primary"] == 1
    flags = out.set_index("cn")
    assert flags.loc[1, "primary_cohort"] and flags.loc[1, "pre_crops"] and flags.loc[1, "post_crops"]
    assert flags.loc[8, "exclusion_reason"] == "pre_crops_missing"
    assert json.loads((workspace.derived / "cohort_flow.json").read_text()) == summary


def test_cohort_cli_requires_both_ct_by_default() -> None:
    parse = K.build_parser().parse_args
    assert parse([]).require_post_ct and parse(["--require-post-ct"]).require_post_ct
    assert not parse(["--no-post-ct"]).require_post_ct and not parse([]).no_pre_ct
    with pytest.raises(SystemExit):
        parse(["--require-post-ct", "--no-post-ct"])
