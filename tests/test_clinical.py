"""Tests for clinical covariate, endpoint and form-count curation on synthetic trial forms."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmdsurv.config import CLINICAL_SLOTS, Paths, patient_id_from_case
from lmdsurv.data import clinical as cl

# ----------------------------------------------------------------------------- fixtures
YN = {"1": "No", "2": "Yes"}
DICT_VARS: list[tuple[str, str, str, dict[str, str]]] = [
    ("A0", "entryage", "Patient age at Registration", {}),
    ("A0", "a0e9", "ETHNIC CATEGORY", {"1": "Hispanic or Latino", "2": "Not Hispanic or Latino", "9": "Unknown"}),
    ("A0", "a0e11", "GENDER", {"1": "Male", "2": "Female"}),
    ("A0", "a0e19", "RACE:  AMERICAN INDIAN OR ALASKAN NATIVE", YN),
    ("A0", "a0e20", "RACE:  ASIAN", YN),
    ("A0", "a0e21", "RACE:  BLACK OR AFRICAN AMERICAN", YN),
    ("A0", "a0e22", "RACE:  NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER", YN),
    ("A0", "a0e23", "RACE:  WHITE", YN),
    ("A0", "a0e24", "RACE:  UNKNOWN", YN),
    ("A1", "a1e3", "ELIGIBILITY STATUS", {"2": "Ineligible"}),
    ("I1", "i1e2", "PATIENT'S WEIGHT", {}),
    ("I1", "i1e5", "PERFORMANCE STATUS", {"0": "Fully active", "1": "Ambulatory", "99": "Unknown"}),
    ("I1", "i1e6", "CLINICAL STAGE", {"1": "IIB", "2": "IIIA", "3": "IIIB", "4": "Other, specify"}),
    ("I1", "i1e7", "OTHER, SPECIFY", {}),
    ("O1", "o1e1", "WAS DISEASE STATUS UPSTAGED BASED ON PET", {}),
    ("O1", "o1e2", "PROVIDE STAGE", {"1": "IIB", "2": "IIIA", "3": "IIIB", "4": "IV"}),
    ("O1", "o1e50", "HISTOLOGY", {"1": "Squamous cell carcinoma", "2": "Adenocarcinoma"}),
    ("TF", "tfe1", "WAS CHEMOTHERAPY COMPLETED ACCORDING TO PRESCRIBED PLAN", {"1": "No-Not Initiated", "2": "No", "3": "Yes"}),
    ("T1", "t1e1", "DID RADIOTHERAPY COMMENCE", YN),
    ("T1", "t1e2d", "Days from Base_dt to DATE OF FIRST TREATMENT", {}),
    ("T1", "t1e3d", "Days from Base_dt to DATE OF LAST TREATMENT", {}),
    ("T1", "t1e12", "FRACTIONS - TOTAL TO GROSS TUMOR", {}),
    ("T1", "t1e13", "DOSE - TOTAL TO GROSS TUMOR", {}),
    ("TA", "tae1", "PROTOCOL TIME POINT", {"1": "Baseline PET", "2": "Post-treatment PET"}),
    ("TA", "tae3", "PET IMAGING COMPLETED", YN),
    ("TA", "tae7d", "Days from Base_dt to DATE OF PET IMAGING", {}),
    ("TA", "tae14", "BLOOD GLUCOSE AT START OF PET IMAGING", {}),
    ("TA", "tae15", "PATIENTS WEIGHT", {}),
    ("TA", "tae16", "PATIENT HEIGHT", {}),
    ("LE", "lee3", "IS PRE-RT IMAGE AVAILABLE FOR REVIEW", YN),
    ("LE", "lee4", "PRE-RT: TUMOR MAX SUV", {}),
    ("LE", "lee5", "PRE-RT: PEAK SUV", {}),
    ("LE", "lee6", "PRE-RT: NUMBER OF HYPERMETABOLIC LESIONS", {}),
    ("LE", "lee7", "PRE-RT: TOTAL METABOLIC TUMOR VOLUME", {}),
    ("LE", "lee9", "IS POST-RT IMAGE AVAILABLE FOR REVIEW", YN),
    ("LE", "lee10", "POST-RT: TUMOR MAX SUV", {}),
    ("LE", "lee11", "POST-RT: PEAK SUV", {}),
    ("LE", "lee12", "POST-RT: NUMBER OF HYPERMETABOLIC LESIONS", {}),
    ("LE", "lee14", "POST-RT: TOTAL METABOLIC TUMOR VOLUME", {}),
    ("LE", "lee19d", "Days from Base_dt to DATE FORM COMPLETED", {}),
    ("F1", "f1e1d", "Days from Base_dt to DATE OF LAST CLINICAL ASSESSMENT", {}),
    ("F1", "f1e2", "PATIENT'S VITAL STATUS", {"1": "Alive", "2": "Dead", "3": "Lost", "9": "Dead, date unknown"}),
    ("F1", "f1e3d", "Days from Base_dt to DATE OF LAST CONTACT OR DEATH", {}),
    ("F2", "f2e1d", "Days from Base_dt to DATE OF LAST CLINICAL ASSESSMENT", {}),
    ("F2", "f2e2", "PATIENT'S VITAL STATUS", {"1": "Alive", "2": "Dead"}),
    ("F2", "f2e3d", "Days from Base_dt to DATE OF LAST CONTACT OR DEATH", {}),
    ("DS", "dse1", "END OF STUDY STATUS", {"1": "Completed", "2": "Premature discontinuation"}),
    ("DS", "dse2d", "Days from Base_dt to DATE OF PREMATURE DISCONTINUATION", {}),
    ("DS", "dse3", "PRIMARY REASON FOR PREMATURE DISCONTINUATION", {"1": "Withdrew", "2": "Death", "3": "Lost"}),
]
for _form, _p in (("IM", "ime"), ("QZ", "qze"), ("Q2", "q2e")):
    DICT_VARS += [
        (_form, f"{_p}5", "TIMEPOINT OF PET-IMAGING", {"1": "Pre-treatment", "2": "Post-treatment"}),
        (_form, f"{_p}12", "IMAGE QUALITY", {}),
        (_form, f"{_p}18", "SEMI QUANTITATIVE ASSESSMENT 1 - LUNG - SUV PEAK", {}),
        (_form, f"{_p}43", "SEMI QUANTITATIVE ASSESSMENT 2 - LUNG - SUV PEAK", {}),
        (_form, f"{_p}132", "SEMI QUANTITATIVE ASSESSMENT 1 - LUNG - SUV MAX", {}),
        (_form, f"{_p}133", "SEMI QUANTITATIVE ASSESSMENT 1 - REGIONAL LYMPH NODES - SUV MAX", {}),
        (_form, f"{_p}143", "SEMI QUANTITATIVE ASSESSMENT 2 - LUNG - SUV MAX", {}),
    ]


def write_dictionary(path: Path) -> None:
    lines = ["===================== FORM Form Index =====================", "form=A0 | form_desc=x", ""]
    forms: dict[str, list[str]] = {}
    for form, var, label, opts in DICT_VARS:
        rows = forms.setdefault(form, [])
        head = f"Form element number=1 | Variable Name={var} | Variable Label={label} | Data Type=#"
        items = list(opts.items())
        if items:
            rows.append(f"{head} | Option Code={items[0][0]} | Option Description={items[0][1]}")
            rows.extend(f"Option Code={k} | Option Description={v}" for k, v in items[1:])
        else:
            rows.append(f"{head} | Option Description=best8.")
    for form, rows in forms.items():
        lines += ["", f"===================== FORM {form} =====================", *rows]
    path.write_text("\n".join(lines) + "\n")


def _csv(directory: Path, form: str, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(directory / f"{form}.csv", index=False)


@pytest.fixture()
def workspace(tmp_path: Path) -> Paths:
    paths = Paths(workspace=tmp_path)
    s1 = paths.forms_sample
    s2 = paths.forms_honest_broker
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    write_dictionary(paths.data / "clinical" / "data_dictionary.txt")
    race0 = {f"a0e{i}": 1 for i in range(19, 25)}
    # sample cohort: cases 1-3; honest broker: cases 4-6
    _csv(s1, "A0", [
        {"cn": 1, "entryage": 60, "a0e9": 2, "a0e11": 1, **{**race0, "a0e23": 2}},
        {"cn": 2, "entryage": 70, "a0e9": 9, "a0e11": 2, **{**race0, "a0e20": 2, "a0e23": 2}},
        {"cn": 3, "entryage": 150, "a0e9": 1, "a0e11": 1, **{**race0, "a0e24": 2}},
    ])
    _csv(s2, "A0", [
        {"cn": 4, "entryage": 55, "a0e9": 2, "a0e11": 2, **{**race0, "a0e21": 2}},
        {"cn": 5, "entryage": 65, "a0e9": 2, "a0e11": 1, **{**race0, "a0e23": 2}},
        {"cn": 6, "entryage": 75, "a0e9": 2, "a0e11": 1, **{**race0, "a0e23": 2}},
    ])
    _csv(s1, "I1", [
        {"cn": 1, "i1e2": 80, "i1e5": 0, "i1e6": 2, "i1e7": None},
        {"cn": 2, "i1e2": 60, "i1e5": 1, "i1e6": 4, "i1e7": "TxN2M0"},
        {"cn": 3, "i1e2": 70, "i1e5": 99, "i1e6": 3, "i1e7": None},
    ])
    _csv(s2, "I1", [{"cn": 4, "i1e2": 65, "i1e5": 1, "i1e6": 3, "i1e7": None}])
    _csv(s1, "O1", [{"cn": 1, "o1e1": 1, "o1e2": 2, "o1e50": 2}])
    _csv(s2, "O1", [{"cn": 4, "o1e1": 1, "o1e2": 3, "o1e50": None}])
    _csv(s1, "TF", [{"cn": 1, "tfe1": 3}, {"cn": 2, "tfe1": 2}, {"cn": 3, "tfe1": 1}])
    _csv(s2, "TF", [{"cn": 4, "tfe1": 3}])
    _csv(s1, "T1", [
        {"cn": 1, "t1e1": 2, "t1e2d": 10, "t1e3d": 55, "t1e12": 33, "t1e13": 60.0},
        {"cn": 2, "t1e1": 1, "t1e2d": None, "t1e3d": None, "t1e12": None, "t1e13": None},
        {"cn": 3, "t1e1": 2, "t1e2d": 20, "t1e3d": -5, "t1e12": 30, "t1e13": 0.0},
    ])
    _csv(s2, "T1", [{"cn": 4, "t1e1": 2, "t1e2d": 5, "t1e3d": 50, "t1e12": 35, "t1e13": 70.0}])
    _csv(s1, "TA", [
        {"cn": 1, "tae1": 1, "tae3": 2, "tae7d": -10, "tae14": 90, "tae15": 80, "tae16": 175},
        {"cn": 1, "tae1": 2, "tae3": 2, "tae7d": 160, "tae14": 95, "tae15": 78, "tae16": 175},
        {"cn": 2, "tae1": 1, "tae3": 2, "tae7d": -5, "tae14": 90, "tae15": 60, "tae16": 160},
        {"cn": 2, "tae1": 2, "tae3": 1, "tae7d": None, "tae14": None, "tae15": None, "tae16": None},
        {"cn": 3, "tae1": 1, "tae3": 2, "tae7d": 300, "tae14": 90, "tae15": 70, "tae16": 100},
        {"cn": 3, "tae1": 2, "tae3": 2, "tae7d": 100, "tae14": 90, "tae15": 70, "tae16": 170},
    ])
    _csv(s2, "TA", [
        {"cn": 4, "tae1": 1, "tae3": 2, "tae7d": -3, "tae14": 90, "tae15": 65, "tae16": 165},
        {"cn": 4, "tae1": 2, "tae3": 2, "tae7d": 150, "tae14": 90, "tae15": 64, "tae16": 165},
    ])
    _csv(s1, "LE", [
        {"cn": 1, "lee3": 2, "lee4": 12.0, "lee5": 10.0, "lee6": 2, "lee7": 30.0, "lee9": None,
         "lee10": None, "lee11": None, "lee12": None, "lee14": None, "lee19d": 100},
        {"cn": 1, "lee3": 2, "lee4": None, "lee5": None, "lee6": None, "lee7": None, "lee9": 2,
         "lee10": 0.0, "lee11": 0.0, "lee12": 0, "lee14": 0.0, "lee19d": 200},
        {"cn": 2, "lee3": 2, "lee4": 8.0, "lee5": 7.0, "lee6": 1, "lee7": 10.0, "lee9": 1,
         "lee10": 5.0, "lee11": 4.0, "lee12": 1, "lee14": 2.0, "lee19d": 150},
    ])
    _csv(s2, "LE", [{"cn": 4, "lee3": 2, "lee4": 20.0, "lee5": 18.0, "lee6": 3, "lee7": 80.0, "lee9": 2,
                     "lee10": 6.0, "lee11": 5.0, "lee12": 1, "lee14": 4.0, "lee19d": 300}])
    for form, p in (("IM", "ime"), ("QZ", "qze"), ("Q2", "q2e")):
        _csv(s1, form, [
            {"cn": 1, f"{p}5": 1, f"{p}18": 9.0, f"{p}43": None, f"{p}132": 10.0, f"{p}133": 4.0, f"{p}143": None},
            {"cn": 1, f"{p}5": 1, f"{p}18": 11.0, f"{p}43": None, f"{p}132": 12.0, f"{p}133": 3.0, f"{p}143": None},
            {"cn": 1, f"{p}5": 2, f"{p}18": None, f"{p}43": 2.0, f"{p}132": None, f"{p}133": None, f"{p}143": 3.0},
        ])
        _csv(s2, form, [{"cn": 4, f"{p}5": 1, f"{p}18": 5.0, f"{p}43": None, f"{p}132": 6.0,
                         f"{p}133": None, f"{p}143": None}])
    # Follow-up and end-of-study forms.
    _csv(s1, "F1", [
        {"cn": 1, "f1e1d": 100, "f1e2": 1, "f1e3d": 100},
        {"cn": 1, "f1e1d": 290, "f1e2": 2, "f1e3d": 300},
        {"cn": 2, "f1e1d": 500, "f1e2": 1, "f1e3d": None},
        {"cn": 2, "f1e1d": 780, "f1e2": 1, "f1e3d": 800},
        {"cn": 3, "f1e1d": 390, "f1e2": 2, "f1e3d": 400},
    ])
    _csv(s1, "F2", [{"cn": 2, "f2e1d": 600, "f2e2": 1, "f2e3d": 610}])
    _csv(s1, "DS", [
        {"cn": 1, "dse1": 2, "dse2d": 302, "dse3": 2},
        {"cn": 3, "dse1": 2, "dse2d": 500, "dse3": 2},
    ])
    _csv(s2, "F1", [
        {"cn": 4, "f1e1d": 190, "f1e2": 2, "f1e3d": 200},
        {"cn": 4, "f1e1d": 350, "f1e2": 1, "f1e3d": 350},
    ])
    _csv(s2, "F2", [])
    _csv(s2, "DS", [{"cn": 5, "dse1": 2, "dse2d": 150, "dse3": 2}])
    for d in (s1, s2):
        for form in ("A1",):
            _csv(d, form, [{"cn": 1, "a1e3": 1}] if d == s1 else [])
    return paths.ensure()


# ----------------------------------------------------------------------------- tests
def test_dictionary_parser(workspace: Paths) -> None:
    dic = cl.Dictionary.from_file(workspace.data / "clinical" / "data_dictionary.txt")
    info = dic.require("A0", "a0e11", "GENDER")
    assert info.options == {"1": "Male", "2": "Female"}
    assert dic.info("I1", "I1E6").options["3"] == "IIIB"
    with pytest.raises(ValueError):
        dic.require("A0", "a0e11", "WEIGHT")
    sections = cl._pet_sections(dic, "Q2")
    assert sorted(sections["pre"]["suvmax"]) == ["q2e132", "q2e133"]
    assert sections["post"]["suvpeak"] == ["q2e43"]


@pytest.mark.parametrize("text,expected", [
    ("stage IV", 4.0), ("TxN2M0", 2.0), ("IIIB", 3.0), ("T2N3M0", 3.0), ("stage 3", math.nan), (None, math.nan),
])
def test_parse_stage_text(text: object, expected: float) -> None:
    got = cl.parse_stage_text(text)
    assert (math.isnan(got) and math.isnan(expected)) or got == expected


def test_collapse_race() -> None:
    base = {f"a0e{i}": 1 for i in range(19, 25)}
    df = pd.DataFrame([{**base, "a0e23": 2}, {**base, "a0e20": 2, "a0e23": 2}, {**base, "a0e24": 2}, base])
    out = cl.collapse_race(df)
    assert out.iloc[0] == 5 and out.iloc[1] == cl.RACE_MULTIPLE
    assert np.isnan(out.iloc[2]) and np.isnan(out.iloc[3])


def test_clinical_and_endpoints(workspace: Paths) -> None:
    dic = cl.Dictionary.from_file(workspace.data / "clinical" / "data_dictionary.txt")
    forms = cl.load_forms(workspace)
    c = cl.build_clinical(forms, dic).set_index("cn")
    assert list(c.columns[:2]) == ["patient_id", "partition"]
    assert c.loc[4, "partition"] == "honest_broker" and c.loc[1, "patient_id"] == patient_id_from_case(1)
    for slot in CLINICAL_SLOTS:
        assert c[slot].dtype == np.float64
        assert (c[f"{slot}_missing"] == c[slot].isna()).all()
    assert c["smoking"].isna().all()
    # registration covariates
    assert np.isnan(c.loc[3, "age"]) and "age_implausible" in c.loc[3, "qc_flags"]
    assert c.loc[1, "race"] == 5 and c.loc[2, "race"] == 6 and np.isnan(c.loc[3, "race"]) and c.loc[4, "race"] == 3
    assert np.isnan(c.loc[2, "ethnicity"]) and c.loc[3, "ethnicity"] == 1
    # I1 / O1
    assert c.loc[1, "ecog"] == 0 and np.isnan(c.loc[3, "ecog"])
    assert c.loc[2, "clinical_stage"] == 2 and c.loc[2, "i1_stage_code"] == 4
    assert c.loc[1, "histology"] == 2 and np.isnan(c.loc[4, "histology"])
    assert np.isnan(c.loc[5, "ecog"]) and c.loc[5, "has_i1"] == 0
    # treatment
    assert c.loc[1, "chemo_completed"] == 1 and c.loc[2, "chemo_completed"] == 0 and c.loc[3, "chemo_completed"] == 0
    assert c.loc[2, "rt_commenced"] == 0 and c.loc[2, "rt_fractions"] == 0 and c.loc[2, "rt_dose_gy"] == 0
    assert c.loc[1, "rt_duration_days"] == 45 and c.loc[1, "rt_dose_gy"] == 60
    assert np.isnan(c.loc[3, "rt_duration_days"]) and np.isnan(c.loc[3, "rt_dose_gy"])
    # PET technical form
    assert c.loc[1, "scan_interval_days"] == 170 and c.loc[1, "both_pet_completed"] == 1
    assert c.loc[2, "post_pet_completed"] == 0 and np.isnan(c.loc[2, "post_pet_day"])
    assert np.isnan(c.loc[3, "scan_interval_days"]) and c.loc[3, "scan_interval_raw_days"] == -200
    assert np.isnan(c.loc[3, "pre_height_cm"]) and c.loc[3, "height_cm"] == 170
    # LE: latest form with gaps filled from the earlier form
    assert c.loc[1, "le_pre_suvmax"] == 12.0 and c.loc[1, "le_post_suvmax"] == 0.0
    assert c.loc[2, "le_post_review"] == 0 and np.isnan(c.loc[2, "le_post_suvmax"])
    # PET read forms: per-form site maximum, median over repeated reads
    assert c.loc[1, "q2_pre_suvmax"] == 11.0 and c.loc[1, "q2_pre_suvpeak"] == 10.0
    assert c.loc[1, "im_post_suvmax"] == 3.0 and c.loc[1, "qz_pre_n_reads"] == 2

    e, conf = cl.build_endpoints(forms)
    e = e.set_index("cn")
    # 1: follow-up death 300 and DS death 302 agree -> earliest
    assert e.loc[1, "os_event"] == 1 and e.loc[1, "os_days"] == 300 and e.loc[1, "endpoint_resolved"] == 1
    assert e.loc[1, "endpoint_source"] == "death:F1/F2+DS"
    # 2: censored at the latest contact across F1/F2
    assert e.loc[2, "os_event"] == 0 and e.loc[2, "os_days"] == 800 and e.loc[2, "n_followup_forms"] == 3
    # 3: inconsistent death days -> flagged, unresolved, follow-up day used
    assert e.loc[3, "flag_death_day_discrepancy"] == 1 and e.loc[3, "endpoint_resolved"] == 0
    assert e.loc[3, "death_day"] == 400
    # 4: alive contact documented after death -> contradiction
    assert e.loc[4, "flag_alive_contact_after_death"] == 1 and e.loc[4, "endpoint_resolved"] == 0
    # 5: death only on the end-of-study form
    assert e.loc[5, "os_event"] == 1 and e.loc[5, "os_days"] == 150 and e.loc[5, "has_followup"] == 0
    assert e.loc[5, "endpoint_source"] == "death:DS"
    # 6: no information at all
    assert np.isnan(e.loc[6, "os_days"]) and e.loc[6, "flag_no_followup"] == 1 and e.loc[6, "endpoint_resolved"] == 0
    assert {"death_day_discrepancy", "alive_contact_after_death", "no_followup"} <= set(conf["flag"])

    counts = cl.form_counts(c.reset_index(), e.reset_index())
    assert counts["combined"]["n_registered"] == 6
    assert counts["sample"]["n_followed"] == 3 and counts["sample"]["n_dead"] == 2
    assert counts["hb"]["n_followed"] == 1 and counts["hb"]["pct_dead"] == 100.0
    assert counts["combined"]["n_pet_both"] == 3 and counts["sample"]["n_le_post"] == 1
    assert counts["sample"]["n_stage_other"] == 1 and counts["sample"]["n_i1"] == 3


def test_run_end_to_end_is_idempotent(workspace: Paths) -> None:
    counts = cl.run(workspace, force=False)
    outs = cl.output_paths(workspace)
    assert all(p.exists() for p in outs.values())
    assert counts["combined"]["n_registered"] == 6
    assert json.loads(outs["counts"].read_text()) == counts
    mtime = outs["clinical"].stat().st_mtime
    assert cl.is_up_to_date(workspace)
    cl.run(workspace, force=False)
    assert outs["clinical"].stat().st_mtime == mtime
    status = json.loads((workspace.status / "clinical.json").read_text())
    assert status["state"] == "done"
    parquet = pd.read_parquet(outs["endpoints"])
    assert set(parquet["partition"]) == {"sample", "honest_broker"}
