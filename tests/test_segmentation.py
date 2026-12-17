"""Tests for organ masks, the lesion stage (pre-treatment and read-guided post-treatment rules), summaries,
parameter tuning and QC montages on synthetic phantoms."""
from __future__ import annotations

import json
import time
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from lmdsurv.config import Paths, patient_id_from_case
from lmdsurv.data import qc_montage as qcm
from lmdsurv.data import segmentation as seg

SP = 4.0                      # isotropic phantom spacing (mm)
SHAPE = (70, 64, 64)          # (z, y, x)
L = seg.TS_LABELS


def _ellipsoid(center_zyx, radii_mm, shape=SHAPE, sp=SP) -> np.ndarray:
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    d = sum(((g - c) * sp / r) ** 2 for g, c, r in zip((zz, yy, xx), center_zyx, radii_mm))
    return d <= 1.0


def make_phantom(tumour: bool = True, shift_vox: tuple[int, int, int] = (0, 0, 0), t1_suv: float | None = 12.0,
                 t2_suv: float | None = 7.0) -> dict[str, np.ndarray]:
    """Thorax phantom: body, lungs, heart with hot myocardium, aorta, liver, spine and lesions.

    Array axes are (z, y, x) with identity direction: x increases to the patient's
    left, y posteriorly and z superiorly.
    """
    sz, sy, sx = shift_vox
    c = lambda z, y, x: (z + sz, y + sy, x + sx)  # noqa: E731
    body = np.zeros(SHAPE, bool)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    body |= (((yy - (32 + sy)) * SP / 80.0) ** 2 + ((xx - (32 + sx)) * SP / 110.0) ** 2) <= 1.0
    lung_r = _ellipsoid(c(40, 30, 19), (90, 50, 30)) & body
    lung_l = _ellipsoid(c(40, 30, 45), (90, 50, 30)) & body
    heart = _ellipsoid(c(24, 26, 34), (30, 30, 26)) & ~lung_r & ~lung_l
    heart_inner = _ellipsoid(c(24, 26, 34), (22, 22, 18))
    aorta = _ellipsoid(c(45, 38, 32), (70, 7, 7)) & ~heart
    esophagus = _ellipsoid(c(45, 44, 30), (70, 4, 4)) & ~aorta
    spine = _ellipsoid(c(35, 52, 32), (200, 9, 9)) & body
    liver = _ellipsoid(c(6, 30, 22), (24, 50, 40)) & body & ~lung_r & ~heart
    rib = _ellipsoid(c(40, 30, 9), (8, 8, 6)) & body & ~lung_r
    labels = np.zeros(SHAPE, np.uint8)
    labels[lung_r] = L["lung_upper_lobe_right"]
    labels[lung_l] = L["lung_upper_lobe_left"]
    labels[heart] = L["heart"]
    labels[aorta] = L["aorta"]
    labels[esophagus] = L["esophagus"]
    labels[spine] = 33           # vertebra T11 (bone group)
    labels[liver] = L["liver"]
    labels[rib] = 104            # right rib 1 (bone group)

    rng = np.random.default_rng(0)
    suv = np.where(body, 0.8, 0.02).astype(np.float32)
    suv[lung_r | lung_l] = 0.4
    suv[heart] = 6.0                       # myocardium
    suv[heart_inner] = 1.6                 # ventricular blood pool
    suv[aorta] = 1.6
    suv[liver] = 2.0
    suv[spine] = 1.2
    ct = np.where(body, 40.0, -1000.0).astype(np.float32)
    ct[lung_r | lung_l] = -820.0
    ct[spine | rib] = 700.0
    if tumour:
        t1 = _ellipsoid(c(48, 30, 17), (14, 14, 14))          # right upper lobe primary
        t2 = _ellipsoid(c(52, 28, 47), (9, 9, 9))             # left lung secondary lesion
        suv[rib] = 8.0                                        # rib uptake next to the lung
        if t1_suv is not None:
            suv[t1] = t1_suv
            ct[t1] = 30.0
        if t2_suv is not None:
            suv[t2] = t2_suv
            ct[t2] = 30.0
    suv = suv + rng.normal(0, 0.03, SHAPE).astype(np.float32)
    suv = np.clip(suv, 0, None)
    return {"suv": suv, "ct": ct, "labels": labels, "body": body}


def _img(arr: np.ndarray, dtype=sitk.sitkFloat32) -> sitk.Image:
    im = sitk.GetImageFromArray(arr)
    im = sitk.Cast(im, dtype)
    im.SetSpacing((SP, SP, SP))
    im.SetOrigin((-128.0, -128.0, -500.0))
    return im


def _volumes(ph: dict[str, np.ndarray], with_ct: bool = True) -> seg.VisitVolumes:
    pet = _img(ph["suv"])
    return seg.VisitVolumes(pet_img=pet, ref=pet, suv=ph["suv"], ct=ph["ct"] if with_ct else None,
                            ct_coverage=np.ones(SHAPE, bool) if with_ct else None, spacing=(SP, SP, SP))


def write_visit(paths: Paths, pid: str, visit: str, ph: dict[str, np.ndarray], *, with_ct: bool = True,
                with_labels: bool = True, created: float = 1.0, suv_mode: str = "computed_bqml") -> None:
    nd = paths.nifti / pid / visit
    nd.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(_img(ph["suv"]), str(nd / "pet_suv.nii.gz"))
    if with_ct:
        sitk.WriteImage(_img(ph["ct"], sitk.sitkInt16), str(nd / "ct.nii.gz"))
        sitk.WriteImage(_img(ph["ct"]), str(nd / "ct_on_pet.nii.gz"))
    meta = {"patient_id": pid, "visit": visit, "status": "ok", "created": created, "convert_version": 4,
            "qc_flags": [] if with_ct else ["no_ct"],
            "pet": {"series_uid": f"{pid}.{visit}.pt", "geometry": {"size": [64, 64, 70], "spacing": [SP] * 3}},
            "ct": {"series_uid": f"{pid}.{visit}.ct"} if with_ct else None, "suv": {"mode": suv_mode}}
    (nd / "meta.json").write_text(json.dumps(meta))
    if with_ct and with_labels:
        md = paths.masks / pid / visit
        md.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(_img(ph["labels"], sitk.sitkUInt8), str(md / seg.TOTALSEG_FILE))
        fp = seg.input_fingerprint(meta, True)
        (md / seg.TOTALSEG_META).write_text(json.dumps({"inputs": fp, "mode": "fast", "status": "ok",
                                                         "created": 2.0, "attempts": 1}))


@pytest.fixture(scope="module")
def phantom() -> dict[str, np.ndarray]:
    return make_phantom()


# --------------------------------------------------------------------------- geometry
def test_peak_kernel_is_one_ml_and_normalised():
    k = seg.peak_kernel((SP, SP, SP))
    assert k.sum() == pytest.approx(1.0, abs=1e-5)
    eff_ml = (k > 0).sum() * SP ** 3 / 1000.0
    assert 0.8 < eff_ml < 3.0
    uniform = np.full((20, 20, 20), 3.0, np.float32)
    assert seg.suv_peak_map(uniform, k)[10, 10, 10] == pytest.approx(3.0, rel=1e-4)


def test_dilate_erode_mm():
    m = np.zeros((21, 21, 21), bool)
    m[10, 10, 10] = True
    d = seg.dilate_mm(m, 4.0, (2.0, 2.0, 2.0))
    assert d.sum() == seg.ball_offsets(4.0, (2.0, 2.0, 2.0)).sum()
    assert seg.erode_mm(d, 2.0, (2.0, 2.0, 2.0)).sum() < d.sum()


def test_field_of_view_mask():
    ref = _img(np.zeros(SHAPE, np.float32))
    small = sitk.Image(10, 10, 10, sitk.sitkUInt8)
    small.SetSpacing((SP, SP, SP))
    small.SetOrigin((-128.0, -128.0, -500.0))
    fov = seg.field_of_view_mask(ref, small)
    assert fov[:10, :10, :10].all() and fov.sum() == 1000


def test_processing_grid_roundtrip_for_flipped_direction():
    arr = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    img = sitk.GetImageFromArray(arr)
    img.SetDirection((-1, 0, 0, 0, 1, 0, 0, 0, 1))
    ref = seg.to_processing_grid(img)
    assert np.allclose(np.array(ref.GetDirection()).reshape(3, 3), np.eye(3))
    vol = seg.VisitVolumes(img, ref, sitk.GetArrayFromImage(ref), None, None, (1.0, 1.0, 1.0))
    back = sitk.GetArrayFromImage(vol.to_output(sitk.GetArrayFromImage(ref), np.float32))
    assert np.array_equal(back, arr)


# --------------------------------------------------------------------------- organs
def test_organs_from_labels_and_mediastinum(phantom):
    vol = _volumes(phantom)
    org = seg.organs_from_labels(phantom["labels"], vol, "totalsegmentator")
    m = org.masks
    assert set(m) == set(seg.ORGAN_FILES)
    assert m["mediastinum"].sum() > 0
    assert not (m["mediastinum"] & (m["lung_left"] | m["lung_right"] | m["heart"])).any()
    # Mediastinum lies between the lungs (x) and the body covers everything.
    xs = np.where(m["mediastinum"].any(axis=(0, 1)))[0]
    assert xs.min() > 15 and xs.max() < 50
    assert m["body"][m["lung_left"]].all()


def test_organs_from_ct_threshold_sides(phantom):
    vol = _volumes(phantom)
    org = seg.organs_from_ct_threshold(vol)
    truth_l = phantom["labels"] == L["lung_upper_lobe_left"]
    truth_r = phantom["labels"] == L["lung_upper_lobe_right"]
    dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())  # noqa: E731
    assert dice(org.masks["lung_left"], truth_l) > 0.85
    assert dice(org.masks["lung_right"], truth_r) > 0.85
    assert org.masks["heart"].sum() > 0


def test_atlas_registration_transfers_labels():
    target = make_phantom(shift_vox=(3, 1, -2))
    atlas = make_phantom()
    fixed = seg._registration_image(target["suv"], _img(target["suv"]))
    moving = seg._registration_image(atlas["suv"], _img(atlas["suv"]))
    tx, _ = seg.register_pet_affine(fixed, moving)
    lab = sitk.GetArrayFromImage(sitk.Resample(_img(atlas["labels"], sitk.sitkUInt8), fixed, tx,
                                               sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
    for name in ("lung_left", "heart"):
        ids = list(seg.TS_GROUPS[name])
        a, b = np.isin(lab, ids), np.isin(target["labels"], ids)
        assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.8


# --------------------------------------------------------------------------- lesions: references and contours
def _organs(ph: dict[str, np.ndarray], with_ct: bool = True) -> tuple[seg.VisitVolumes, seg.OrganSet]:
    vol = _volumes(ph, with_ct)
    return vol, seg.organs_from_labels(ph["labels"], vol, "totalsegmentator")


def test_reference_threshold_from_liver(phantom):
    vol, org = _organs(phantom)
    ref = seg.compute_reference(phantom["suv"], org, vol.spacing, seg.DEFAULT_PARAMS)
    assert ref.kind == "liver"
    assert ref.mean == pytest.approx(2.0, abs=0.05)
    assert ref.threshold == pytest.approx(1.5 * ref.mean + 2 * ref.sd, abs=1e-6)
    assert ref.bloodpool_mean == pytest.approx(1.6, abs=0.1)


def test_rule_seed_level_uses_bloodpool_and_floor():
    ref = seg.Reference("liver", 2.0, 0.2, 100, 3.4, False, bloodpool_mean=1.6, bloodpool_sd=0.2)
    assert seg.rule_seed_level(ref, seg.DEFAULT_PARAMS) == pytest.approx(
        max(seg.DEFAULT_PARAMS.seed_suv_min, 1.6 + seg.DEFAULT_PARAMS.seed_bloodpool_sd * 0.2))
    hot = seg.Reference("liver", 2.0, 0.2, 100, 3.4, False, bloodpool_mean=2.4, bloodpool_sd=0.5)
    p = seg.SegmentationParams(seed_suv_min=2.5, seed_bloodpool_sd=2.0)
    assert seg.rule_seed_level(hot, p) == pytest.approx(3.4)


def test_adaptive_region_threshold_is_background_corrected():
    shape = (41, 41, 41)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    r2 = (zz - 20) ** 2 + (yy - 20) ** 2 + (xx - 20) ** 2
    suv = (1.0 + 9.0 * np.exp(-r2 / (2 * 3.0 ** 2))).astype(np.float32)        # background 1, max 10
    allowed = np.ones(shape, bool)
    p = seg.SegmentationParams(adaptive_fraction=0.41, background_shell_mm=(15.0, 30.0))
    c = seg.adaptive_region(suv, (20, 20, 20), allowed, allowed, (2.0, 2.0, 2.0), p, floor=0.5, hot_level=2.5)
    assert c is not None
    assert c.background == pytest.approx(1.0, abs=0.01)
    assert c.threshold == pytest.approx(1.0 + 0.41 * 9.0, abs=0.02)
    region = np.zeros(shape, bool)
    region[c.box] = c.mask
    assert (suv[region] >= c.threshold).all()
    assert region.sum() == int(((suv >= c.threshold)).sum())        # the whole connected blob
    p50 = seg.SegmentationParams(adaptive_fraction=0.5)
    c50 = seg.adaptive_region(suv, (20, 20, 20), allowed, allowed, (2.0, 2.0, 2.0), p50, floor=0.5, hot_level=2.5)
    assert c50.mask.sum() < c.mask.sum()


def test_thoracic_search_region_excludes_chest_wall_and_bone(phantom):
    vol, org = _organs(phantom)
    search = seg.thoracic_search_region(org, vol.spacing)
    lungs = org.masks["lung_left"] | org.masks["lung_right"]
    assert search[lungs & ~org.aux["bone"]].all()
    assert not (search & org.aux["bone"]).any()
    assert not (search & org.aux["liver"]).any()
    chest_wall = org.masks["body"] & ~seg.dilate_mm(lungs | org.masks["mediastinum"], 8.0, vol.spacing)
    assert (search & chest_wall).sum() < 0.02 * chest_wall.sum()


# --------------------------------------------------------------------------- lesions: pre-treatment rule
def test_pre_rule_detects_lesions_and_excludes_physiology(phantom):
    vol, org = _organs(phantom)
    res = seg.segment_lesions(vol, org, "pre")
    assert res.rule == "pre_unguided" and not res.read_guided
    assert len(res.lesions) == 2
    first, second = res.lesions
    assert first["laterality"] == "right" and first["compartment"] == "lung"
    assert second["laterality"] == "left"
    assert first["tlg"] >= second["tlg"]                                   # labels ordered by TLG
    assert first["suvmax"] == pytest.approx(float(phantom["suv"][res.labels == 1].max()), rel=1e-6)
    assert first["suvmax"] > 11.5 and first["volume_ml"] > 5.0
    assert first["suvpeak"] <= first["suvmax"]
    assert first["tlg"] == pytest.approx(first["suvmean"] * first["volume_ml"], rel=1e-3)
    reasons = {r for rej in res.rejected for r in rej["reasons"]}
    assert "heart_myocardium" in reasons
    union = res.labels > 0
    assert not union[org.masks["heart"]].any()
    assert not union[org.aux["bone"]].any()                               # rib uptake is never segmented
    assert res.labels.dtype == np.uint16


def test_low_contrast_diffuse_uptake_is_rejected():
    ph = make_phantom(t1_suv=None, t2_suv=None)
    diffuse = _ellipsoid((40, 30, 19), (40, 30, 20)) & (ph["labels"] == L["lung_upper_lobe_right"])
    ph["suv"][diffuse] = 1.0
    blob = _ellipsoid((40, 30, 19), (6, 6, 6))
    ph["suv"][blob] = 2.6               # SUVmax just above the seed level on a raised background
    vol, org = _organs(ph)
    res = seg.segment_lesions(vol, org, "pre", seg.SegmentationParams(seed_suv_min=2.5, min_contrast=3.0))
    assert res.lesions == []
    assert any("low_contrast_diffuse_uptake" in r["reasons"] for r in res.rejected)


def test_watershed_splits_touching_lesions():
    ph = make_phantom(t1_suv=None, t2_suv=None)
    lung = ph["labels"] == L["lung_upper_lobe_right"]
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    a = np.exp(-(((zz - 44) ** 2 + (yy - 30) ** 2 + (xx - 17) ** 2) * SP ** 2) / (2 * 6.0 ** 2))
    b = np.exp(-(((zz - 50) ** 2 + (yy - 30) ** 2 + (xx - 17) ** 2) * SP ** 2) / (2 * 6.0 ** 2))
    ph["suv"] = np.where(lung, ph["suv"] + 10.0 * a + 8.0 * b, ph["suv"]).astype(np.float32)
    vol, org = _organs(ph)
    res = seg.segment_lesions(vol, org, "pre", seg.SegmentationParams(adaptive_fraction=0.2, min_contrast=1.5))
    right = [les for les in res.lesions if les["laterality"] == "right"]
    assert len(right) == 2
    assert sorted(round(les["suvmax"]) for les in right) == [8, 10]


def test_symmetric_hilar_pairs_are_physiological():
    def rec(i, x, suv, comp="hilar_or_interface"):
        return {"id": i, "reasons": [], "compartment": comp, "laterality": "left" if x > 0 else "right",
                "midline_offset_mm": float(x), "centroid_mm_xyz": [float(x), 10.0, 100.0], "suvmax": suv}
    records = [rec(1, -40, 15.0, "lung"), rec(2, 45, 3.2), rec(3, -48, 3.6), rec(4, 60, 3.0)]
    records[3]["centroid_mm_xyz"][2] = 160.0                       # not at a mirror position
    seg._symmetric_hilar_rule(records, seg.DEFAULT_PARAMS)
    assert records[1]["reasons"] == records[2]["reasons"] == ["symmetric_hilar_physiologic"]
    assert records[0]["reasons"] == [] and records[3]["reasons"] == []
    # Without a dominant lesion the pair is kept (possible bilateral nodal disease).
    records = [rec(2, 45, 3.2), rec(3, -48, 3.6), rec(5, 0.0, 4.0, "mediastinum")]
    seg._symmetric_hilar_rule(records, seg.DEFAULT_PARAMS)
    assert all(r["reasons"] == [] for r in records)


def test_tail_rule_only_follows_physiological_uptake():
    records = [{"id": 1, "reasons": ["heart_myocardium"], "hotter_neighbours": []},
               {"id": 2, "reasons": [], "hotter_neighbours": [1]},       # shoulder of myocardial uptake
               {"id": 3, "reasons": [], "hotter_neighbours": []},
               {"id": 4, "reasons": [], "hotter_neighbours": [3]}]       # next to a hotter lesion: kept
    seg._physiological_tail_rule(records)
    assert records[1]["reasons"] == ["tail_of_physiological_uptake"]
    assert records[2]["reasons"] == [] and records[3]["reasons"] == []


def _rec(**kw) -> dict:
    base = {"volume_ml": 2.0, "suvmax": 8.0, "contrast": 5.0, "overlap": {}, "ct_mean_hu": 30.0, "ct_peak_hu": 30.0,
            "tail_of_physiological_uptake": False}
    base.update(kw)
    return base


def test_vessel_exclusion_distinguishes_veins_from_arteries():
    ref = seg.Reference("liver", 2.0, 0.2, 100, 3.4, False, bloodpool_mean=1.8, bloodpool_sd=0.25)
    p = seg.DEFAULT_PARAMS
    reasons = lambda r: seg._candidate_reasons(r, 2.5, p, 1.5, ref)  # noqa: E731
    vein = {"great_vessels": 0.8, "systemic_veins": 0.8}
    artery = {"great_vessels": 0.8, "arteries_pulmonary_veins": 0.8}
    assert "great_vessel_bloodpool" in reasons(_rec(overlap=vein, suvmax=12.0))       # tracer stasis
    assert "great_vessel_bloodpool" not in reasons(_rec(overlap=artery, suvmax=12.0))  # tumour on the aorta label
    assert "great_vessel_bloodpool" in reasons(_rec(overlap=artery, suvmax=2.6))       # blood-pool-like uptake


def test_brown_fat_requires_fat_density_of_the_whole_candidate():
    ref = seg.Reference("liver", 2.0, 0.2, 100, 3.4, False, bloodpool_mean=1.8, bloodpool_sd=0.25)
    reasons = lambda r: seg._candidate_reasons(r, 2.5, seg.DEFAULT_PARAMS, 1.5, ref)  # noqa: E731
    assert "brown_fat_density" in reasons(_rec(ct_peak_hu=-110.0, ct_mean_hu=-80.0))
    assert "brown_fat_density" not in reasons(_rec(ct_peak_hu=-110.0, ct_mean_hu=-10.0))
    assert "brown_fat_density" not in reasons(_rec(ct_peak_hu=-110.0, ct_mean_hu=-80.0,
                                                   overlap={"lung_left": 0.6}))


def test_robust_bloodpool_ignores_tumour_on_the_aorta_label():
    ph = make_phantom(t1_suv=None, t2_suv=None)
    aorta = ph["labels"] == L["aorta"]
    zz = np.where(aorta.any(axis=(1, 2)))[0]
    hot = aorta.copy()
    hot[: zz.min() + int(0.85 * (zz.max() - zz.min()))] = False          # upper 15 % of the label is tumour
    ph["suv"][hot] = 15.0
    vol, org = _organs(ph)
    ref = seg.compute_reference(ph["suv"], org, vol.spacing, seg.DEFAULT_PARAMS)
    assert ref.bloodpool_mean == pytest.approx(1.6, abs=0.1) and ref.bloodpool_sd < 0.2


def test_implausible_pet_heart_shift_falls_back_to_ct_heart(phantom):
    vol, org = _organs(phantom)
    p = seg.DEFAULT_PARAMS
    org.aux["heart_pet"] = np.roll(org.masks["heart"], 5, axis=2)
    org.details["heart_pet_shift_mm"] = [0.0, 0.0, 5 * SP]                 # 20 mm lateral: not respiratory
    assert not seg.heart_pet_plausible(org, p)
    assert np.array_equal(seg.pet_heart(org, p), org.masks["heart"])
    org.details["heart_pet_shift_mm"] = [5 * SP, 0.0, 0.0]                 # 20 mm craniocaudal
    assert seg.heart_pet_plausible(org, p)
    assert np.array_equal(seg.pet_heart(org, p), org.aux["heart_pet"])


def test_pre_rule_keeps_at_most_max_lesions_by_tlg():
    recs = [{"id": i, "reasons": [], "tlg": float(i)} for i in range(1, 15)]
    cands = seg.CandidateSet(labels=np.zeros((2, 2, 2), np.int32), records=recs, reference=None, seed_level=2.5,
                             rule_level=2.5, search=np.zeros((2, 2, 2), bool), n_seeds=14, voxel_ml=0.064)
    keep, _ = seg.select_pre(cands, seg.SegmentationParams(max_lesions=10))
    assert keep == list(range(14, 4, -1))
    assert all(r["reasons"] == ["beyond_max_lesions"] for r in recs if r["id"] <= 4)


# --------------------------------------------------------------------------- lesions: post-treatment rules
def test_central_read_scaling_and_negative():
    form = {"review": 1, "suvmax": 3.0, "suvpeak": 2.5, "n_lesions": 1, "n_new_lesions": 0, "mtv_ml": 4.0}
    r = seg.CentralRead.from_form("post", form, "philips_suv_factor")
    assert r.suvmax == pytest.approx(6.0) and r.suvpeak == pytest.approx(5.0) and r.form_suvmax == 3.0
    assert r.mtv_ml == 4.0 and not r.negative
    assert seg.CentralRead.from_form("post", form, "computed_bqml").suvmax == pytest.approx(3.0)
    assert seg.CentralRead.from_form("post", {**form, "n_lesions": 0}, None).negative
    assert seg.CentralRead.from_form("post", {**form, "suvmax": 0.0}, None).negative
    assert seg.CentralRead.from_form("post", {**form, "review": 0}, None) is None
    assert seg.CentralRead.from_form("post", None, None) is None


def _read(**kw) -> seg.CentralRead:
    base = {"review": 1, "suvmax": 12.0, "suvpeak": 11.0, "n_lesions": 1, "n_new_lesions": 0, "mtv_ml": 10.0}
    return seg.CentralRead.from_form("post", {**base, **kw}, None)


def _treated_around_t1(vol: seg.VisitVolumes) -> np.ndarray:
    return seg.dilate_mm(_ellipsoid((48, 30, 17), (14, 14, 14)), 20.0, vol.spacing)


def test_post_read_negative_gives_observed_zero(phantom):
    vol, org = _organs(phantom)
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=0.0, n_lesions=0),
                              treated=_treated_around_t1(vol))
    assert res.rule == "post_read_negative" and res.read_guided
    assert res.lesions == [] and res.labels.max() == 0
    assert res.rejected_counts.get("central_read_no_residual", 0) >= 2


def test_post_read_guided_band_region_and_counts(phantom):
    vol, org = _organs(phantom)
    treated = _treated_around_t1(vol)
    # Read SUVmax matches the treated primary: the left lesion lies outside the treated region.
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=12.0, n_lesions=2), treated=treated)
    assert res.rule == "post_read_guided" and res.rule_details["matched"]
    assert [les["laterality"] for les in res.lesions] == ["right"]
    assert res.lesions[0]["in_treated_region"]
    assert res.rejected_counts.get("outside_treated_region") == 1
    # A new lesion reported by the read: the hotter primary exceeds the band, the new lesion matches.
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=7.0, n_lesions=1, n_new_lesions=1),
                              treated=treated)
    assert [les["laterality"] for les in res.lesions] == ["left"]
    assert not res.lesions[0]["in_treated_region"]
    assert res.rejected_counts.get("suvmax_above_read_band") == 1
    # Both lesions reported (one new): both kept, limited by the read's counts.
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=12.0, n_lesions=2, n_new_lesions=1),
                              treated=treated)
    assert len(res.lesions) == 2
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=12.0, n_lesions=1, n_new_lesions=1),
                              treated=treated)
    assert len(res.lesions) == 1 and res.rejected_counts.get("beyond_read_lesion_count") == 1
    # No candidate within the band: generic-rule lesions inside the treated region only, flagged.
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=30.0, n_lesions=3), treated=treated)
    assert "read_positive_unmatched" in res.flags and not res.rule_details["matched"]
    assert [les["laterality"] for les in res.lesions] == ["right"]
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=30.0), treated=None)
    assert res.lesions == []


def test_post_read_guided_seeds_lesions_below_the_generic_level():
    ph = make_phantom(t1_suv=2.3, t2_suv=None)
    vol, org = _organs(ph)
    pre = seg.segment_lesions(vol, org, "pre")
    assert pre.lesions == []                                    # below the tuned pretreatment seed threshold
    res = seg.segment_lesions(vol, org, "post", read=_read(suvmax=2.3, n_lesions=1), treated=_treated_around_t1(vol))
    assert len(res.lesions) == 1 and res.lesions[0]["suvmax"] == pytest.approx(2.3, abs=0.15)
    assert res.seed_level < seg.rule_seed_level(res.reference, seg.DEFAULT_PARAMS)


def test_post_unguided_rule(phantom):
    vol, org = _organs(phantom)
    res = seg.segment_lesions(vol, org, "post", read=None, treated=None)
    assert res.rule == "post_unguided" and not res.read_guided
    assert {"post_rule_unguided", "treated_region_unavailable"} <= set(res.flags)
    assert len(res.lesions) == 2                                # both SUVmax >= 4 anywhere in the thorax
    low = make_phantom(t1_suv=3.5, t2_suv=3.5)
    vol, org = _organs(low)
    assert seg.segment_lesions(vol, org, "post", treated=None).lesions == []
    res = seg.segment_lesions(vol, org, "post", treated=_treated_around_t1(vol),
                              params=seg.SegmentationParams(percist_liver_factor=1.0, percist_sd_factor=0.0,
                                                            reference_clamp=(0.5, 6.0)))
    assert [les["laterality"] for les in res.lesions] == ["right"]      # focal and inside the treated region


def test_align_lung_masks_recovers_translation():
    a, b = make_phantom(), make_phantom(shift_vox=(2, 1, -2))
    lungs = lambda ph: np.isin(ph["labels"], [L["lung_upper_lobe_left"], L["lung_upper_lobe_right"]])  # noqa: E731
    fixed, moving = lungs(a), lungs(b)
    ref = _img(a["suv"])
    tx, info = seg.align_lung_masks(fixed, ref, moving, ref)
    assert info["lung_dice_after"] > 0.95 > info["lung_dice_before"]
    assert np.allclose(info["translation_mm"], [-2 * SP, 1 * SP, 2 * SP], atol=2.0)


def test_split_instances_valley_and_merge():
    peak = np.zeros((10, 10, 30), np.float32)
    cand = np.zeros_like(peak, bool)
    cand[4:6, 4:6, 2:28] = True
    x = np.arange(30)
    peak[...] = (10 * np.exp(-((x - 6) / 3.0) ** 2) + 9 * np.exp(-((x - 23) / 3.0) ** 2) + 1.0)[None, None, :]
    seeds = [(4, 4, 6), (4, 4, 23)]
    deep = seg.split_instances(cand, peak, seeds, ratio=0.75)
    assert len(np.unique(deep[deep > 0])) == 2
    shallow_peak = np.full_like(peak, 9.5)
    shallow_peak[..., 6] = 10.0
    shallow_peak[..., 23] = 9.8
    merged = seg.split_instances(cand, shallow_peak, seeds, ratio=0.75)
    assert len(np.unique(merged[merged > 0])) == 1
    kept_apart = seg.split_instances(cand, shallow_peak, seeds, ratio=0.75, seed_classes=[0, 1])
    assert len(np.unique(kept_apart[kept_apart > 0])) == 2


# --------------------------------------------------------------------------- pipeline
def write_clinical(paths: Paths, rows: list[dict]) -> None:
    paths.derived.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(paths.derived / "clinical.parquet", index=False)


def _clin(cn: int, partition: str, **kw) -> dict:
    row = {"patient_id": patient_id_from_case(cn), "cn": cn, "partition": partition,
           "le_pre_review": 1, "le_pre_suvmax": 12.0, "le_pre_suvpeak": 10.0, "le_pre_n_lesions": 2,
           "le_pre_mtv": 20.0, "le_post_review": 1, "le_post_suvmax": 0.0, "le_post_suvpeak": 0.0,
           "le_post_n_lesions": 0, "le_post_n_new_lesions": 0, "le_post_mtv": 0.0, "le_post_new_mtv": 0.0}
    row.update(kw)
    return row


def test_process_visit_outputs_provenance_and_idempotence(tmp_path, phantom):
    paths = Paths(workspace=tmp_path)
    pid = patient_id_from_case(901)
    write_visit(paths, pid, "pre", phantom)
    md, nd = paths.masks / pid / "pre", paths.nifti / pid / "pre"
    r = seg.process_visit(pid, "pre", str(nd), str(md), partition="sample")
    assert r["status"] == "ok" and not r["skipped"]
    for name in list(seg.ORGAN_FILES) + ["lesions", "lesion_union"]:
        img = sitk.ReadImage(str(md / f"{name}.nii.gz"))
        assert img.GetSize() == (64, 64, 70)
    assert sitk.ReadImage(str(md / "lesions.nii.gz")).GetPixelID() == sitk.sitkUInt16
    js = json.loads((md / seg.SEGMENTATION_JSON).read_text())
    assert js["organ_source"] == "totalsegmentator" and js["n_lesions"] == 2
    assert js["lesion_rule"] == "pre_unguided" and js["read_guided"] is False and js["partition"] == "sample"
    assert set(js["tuned_parameters"]) == set(seg.TUNED_PARAMETERS)
    assert js["patient_level"]["primary_side"] == "right"
    assert js["rejected"] and all(rej["reasons"] for rej in js["rejected"])
    assert seg.process_visit(pid, "pre", str(nd), str(md), partition="sample")["skipped"]
    # A re-conversion (new meta) invalidates labels and segmentation.
    meta = json.loads((nd / "meta.json").read_text())
    meta["created"] = 99.0
    (nd / "meta.json").write_text(json.dumps(meta))
    r2 = seg.process_visit(pid, "pre", str(nd), str(md), partition="sample")
    assert not r2["skipped"] and r2["organ_source"] == "ct_threshold"


def test_run_segmentation_guided_post_index_agreement_and_qc(tmp_path, phantom, monkeypatch):
    paths = Paths(workspace=tmp_path)
    paths.ensure()
    p1, p2, p3, p4 = (patient_id_from_case(i) for i in (1, 2, 3, 4))
    write_visit(paths, p1, "pre", phantom)
    write_visit(paths, p1, "post", make_phantom(t1_suv=6.0, t2_suv=None))       # residual disease, read positive
    write_visit(paths, p2, "pre", phantom)
    write_visit(paths, p2, "post", make_phantom(t1_suv=5.0), suv_mode="philips_suv_factor")   # read negative
    write_visit(paths, p3, "pre", make_phantom(shift_vox=(2, 0, 1)), with_ct=False)
    write_visit(paths, p4, "post", make_phantom(t1_suv=6.0, t2_suv=None))       # no read, no pre visit
    write_clinical(paths, [
        _clin(1, "sample", le_post_suvmax=6.0, le_post_suvpeak=5.5, le_post_n_lesions=1, le_post_mtv=8.0),
        _clin(2, "honest_broker", le_pre_suvmax=6.0),
        _clin(3, "sample"),
        _clin(4, "honest_broker", le_pre_review=0, le_post_review=0),
    ])
    pd.DataFrame({"patient_id": [p1, p2, p3, p4], "landmark_eligible": [True, True, False, False],
                  "partition": ["sample", "honest_broker", "sample", "honest_broker"]}).to_parquet(
        paths.derived / "cohort.parquet", index=False)
    out = seg.run_segmentation(paths, workers=2, wait_for_labels=True)
    assert out["jobs"] == 6 and out["counts"].get("ok") == 6
    post1 = json.loads((paths.masks / p1 / "post" / seg.SEGMENTATION_JSON).read_text())
    assert post1["lesion_rule"] == "post_read_guided" and post1["read_guided"]
    assert post1["treated_region"]["available"] and (paths.masks / p1 / "post" / seg.TREATED_REGION_FILE).exists()
    assert post1["n_lesions"] == 1 and post1["lesions"][0]["laterality"] == "right"
    assert post1["central_read"]["suvmax"] == 6.0 and post1["central_read"]["suv_scale"] == 1.0
    post2 = json.loads((paths.masks / p2 / "post" / seg.SEGMENTATION_JSON).read_text())
    assert post2["lesion_rule"] == "post_read_negative" and post2["n_lesions"] == 0
    assert post2["central_read"]["suv_scale"] == 2.0
    post4 = json.loads((paths.masks / p4 / "post" / seg.SEGMENTATION_JSON).read_text())
    assert post4["lesion_rule"] == "post_unguided" and "post_rule_unguided" in post4["qc_flags"]
    assert post4["treated_region"]["reason"] == "no_pretreatment_visit"

    index, lesions = seg.build_index(paths)
    assert len(index) == 6 and (index["status"] == "ok").all()
    assert {"partition", "lesion_rule", "read_guided", "read_suvmax"} <= set(index.columns)
    pet_only = index[index["patient_id"] == p3].iloc[0]
    assert pet_only["organ_source"] == "atlas_registration" and not pet_only["has_ct"]
    assert len(lesions) >= 5 and "partition" in lesions
    summary = seg.summarise(index)
    assert summary["lesion_rule"]["post_read_guided"] == 1

    ag = seg.form_agreement(paths, index)
    assert ag["n_matched"] == 5
    assert set(ag["partitions"]) == {"all", "sample", "honest_broker"}
    post = ag["partitions"]["all"]["post"]
    assert post["zero_vs_positive"]["both_zero"] == 1 and post["zero_vs_positive"]["both_pos"] == 1
    assert ag["partitions"]["honest_broker"]["pre"]["n_form_suv_rescaled"] == 0
    assert ag["post_zero_residual"]["all"]["n_post_visits"] == 3
    rc = ag["response_classes"]
    assert rc["n_landmark_eligible"] == 2
    assert rc["all"]["automated"] == {"partial": 1, "complete": 1}
    assert (paths.derived / "segmentation_form_agreement.json").exists()

    # Idempotent; a changed pre-treatment segmentation invalidates the dependent post-treatment visit only.
    # (Follow-up passes run in-process to keep the test fast.)
    monkeypatch.setattr(seg, "ProcessPoolExecutor", _SerialExecutor)
    again = seg.run_segmentation(paths, workers=2, wait_for_labels=True)
    assert again["counts"] == {"skipped": 6}
    seg.process_visit(p1, "pre", str(paths.nifti / p1 / "pre"), str(paths.masks / p1 / "pre"), force=True,
                      partition="sample")
    third = seg.run_segmentation(paths, workers=2, wait_for_labels=True)
    assert third["counts"] == {"skipped": 5, "ok": 1}
    # Visits listed as re-converted after their segmentation are redone.
    (paths.derived / seg.RECONVERTED_FILE).write_text(json.dumps(
        {"created": time.time() + 5, "visits": [{"patient_id": p2, "visit": "pre"}]}))
    fourth = seg.run_segmentation(paths, workers=2, wait_for_labels=True)
    assert fourth["reconverted_redone"] == 1
    assert fourth["counts"] == {"ok": 2, "skipped": 4}            # the re-converted visit and its post visit

    qc = qcm.run_montages(paths, workers=2)
    assert qc["rendered"] == 6 and qc["failed"] == 0
    assert (paths.qc / f"{p1}_post.png").stat().st_size > 1000
    csv = pd.read_csv(paths.qc / qcm.QC_INDEX)
    assert len(csv) == 6 and {"lesion_rule", "read_guided", "partition"} <= set(csv.columns)
    assert qcm.run_montages(paths, workers=2)["rendered"] == 0      # idempotent


def test_tune_uses_development_partition_only(tmp_path, phantom, monkeypatch):
    paths = Paths(workspace=tmp_path)
    paths.ensure()
    write_visit(paths, patient_id_from_case(1), "pre", phantom)
    write_visit(paths, patient_id_from_case(2), "pre", phantom)
    write_clinical(paths, [_clin(1, "sample"), _clin(2, "honest_broker")])
    monkeypatch.setattr(seg, "TUNE_FRACTIONS", (0.41, 0.5))
    monkeypatch.setattr(seg, "TUNE_SEED_MIN", (2.5,))
    monkeypatch.setattr(seg, "TUNE_SEED_SD", (2.0,))
    monkeypatch.setattr(seg, "TUNE_CONTRAST", (2.5,))
    seen: list[str] = []
    real = seg._tune_pre_worker

    def spy(job):
        seen.append(job["partition"])
        return real(job)

    monkeypatch.setattr(seg, "_tune_pre_worker", spy)
    monkeypatch.setattr(seg, "ProcessPoolExecutor", _SerialExecutor)
    rec = seg.tune(paths, stage="pre", workers=1)
    assert seen == ["sample"]
    assert rec["partition"] == "sample" and rec["pre"]["n_visits"] == 1
    assert len(rec["pre"]["grid"]) == 2
    assert set(rec["pre"]["selected"]) == {"adaptive_fraction", "seed_suv_min", "seed_bloodpool_sd", "min_contrast"}
    assert (paths.derived / seg.TUNING_FILE).exists()
    issues = seg.check_tuning_record(paths, seg.SegmentationParams(adaptive_fraction=0.99))
    assert any(i.startswith("adaptive_fraction") for i in issues)


class _SerialExecutor:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return map(fn, items)

    def submit(self, fn, *args):
        fut: Future = Future()
        fut.set_result(fn(*args))
        return fut


def test_totalseg_shard_assignment_is_stable():
    shards = {seg._shard_of(f"P{i}", v, 8) for i in range(50) for v in ("pre", "post")}
    assert shards <= set(range(8)) and len(shards) == 8
    assert seg._shard_of("P1", "pre", 8) == seg._shard_of("P1", "pre", 8)


def test_totalseg_failure_is_retried_once(tmp_path):
    md = tmp_path / "m"
    md.mkdir()
    fp = {"pet_series_uid": "a"}
    (md / seg.TOTALSEG_META).write_text(json.dumps({"inputs": fp, "mode": "fast", "status": "failed",
                                                     "attempts": 1}))
    assert not seg.totalseg_is_current(md, fp, "fast")
    (md / seg.TOTALSEG_META).write_text(json.dumps({"inputs": fp, "mode": "fast", "status": "failed",
                                                     "attempts": 2}))
    assert seg.totalseg_is_current(md, fp, "fast")
    assert not seg.totalseg_is_current(md, fp, "full")


def test_claim_is_exclusive_and_stale_claims_expire(tmp_path):
    md = tmp_path / "visit"
    assert seg._claim(md, stale_after_s=60.0)
    assert not seg._claim(md, stale_after_s=60.0)
    assert seg._claim(md, stale_after_s=-1.0)          # an expired claim is taken over


def test_segmentation_tuning_grid():
    pre = (seg.TUNE_FRACTIONS, seg.TUNE_SEED_MIN, seg.TUNE_SEED_SD, seg.TUNE_CONTRAST)
    assert seg.TUNE_CONTRAST == (1.5, 2.0, 2.5, 3.0, 3.5)
    assert np.prod([len(values) for values in pre]) == 480
    assert len(seg.TUNE_BANDS) * len(seg.TUNE_MARGINS) == 40
    assert {k: getattr(seg.DEFAULT_PARAMS, k) for k in seg.TUNED_PARAMETERS} == {
        "adaptive_fraction": 0.35,
        "seed_suv_min": 4.5,
        "seed_bloodpool_sd": 3.0,
        "min_contrast": 1.5,
        "read_band": (0.9, 1.1),
        "treated_margin_mm": 60.0,
    }


def test_run_requires_labeller_for_unlabelled_ct(tmp_path, phantom, monkeypatch):
    paths = Paths(workspace=tmp_path).ensure()
    write_visit(paths, patient_id_from_case(1), "pre", phantom, with_labels=False)
    monkeypatch.setattr(seg, "totalseg_available", lambda: False)
    with pytest.raises(RuntimeError, match="TotalSegmentator is required"):
        seg.run_all(paths, gpus=[0], per_gpu=1, threads=1, workers=1, mode="fast", qc=False)
    assert json.loads((paths.status / "segment.json").read_text())["state"] == "failed"


@pytest.mark.parametrize("use_cache", [True, False])
def test_run_cached_labels_or_explicit_fallback(tmp_path, phantom, monkeypatch, use_cache):
    paths = Paths(workspace=tmp_path).ensure()
    write_visit(paths, patient_id_from_case(1), "pre", phantom, with_labels=use_cache)
    write_clinical(paths, [_clin(1, "sample")])
    monkeypatch.setattr(seg, "totalseg_available", lambda: not use_cache)
    monkeypatch.setattr(seg, "ProcessPoolExecutor", _SerialExecutor)
    result = seg.run_all(paths, gpus=[0] if use_cache else [], per_gpu=1, threads=1,
                         workers=1, mode="fast", qc=False)
    expected = "totalsegmentator" if use_cache else "ct_threshold"
    assert result["summary"]["organ_source"] == {expected: 1}
    assert result["segment"]["visits_waiting_for_labels"] == 0
