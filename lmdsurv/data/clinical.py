"""Clinical covariates, overall-survival endpoint and partitions from the trial case-report forms.

The released ACRIN 6668 / RTOG 0235 form exports are organised as one CSV per form type and
cohort partition (``set1`` = sample-image cohort, ``set2`` = honest-broker cohort). All date
fields are released as integer days relative to each patient's calendar base date (columns
ending in ``d``); calendar years are de-identified and never used here.

Outputs (written under ``Paths.derived`` unless stated otherwise):

``clinical.parquet``
    One row per registered case: identifiers, partition, the fourteen numeric clinical slots
    of :data:`lmdsurv.config.CLINICAL_SLOTS` (explicit ``NaN`` when missing), visit days and
    completion flags from the PET technical form, lesion-review flags, form-level PET
    measurements for both visits, anthropometrics and plausibility QC flags.
``endpoints.parquet``
    Overall survival from the base date reconciled across follow-up (F1/F2) and end-of-study
    (DS) forms with a fixed source hierarchy, plus per-patient conflict flags.
``endpoint_conflicts.csv``
    Long-format listing of every flagged endpoint contradiction.
``form_counts.json``
    Descriptive form-level counts per partition and combined.

Command line::

    python -m lmdsurv.data.clinical            # skips when outputs are up to date
    python -m lmdsurv.data.clinical --force    # recompute everything
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import CLINICAL_SLOTS, Paths, get_paths, patient_id_from_case
from ..status import StatusWriter

log = logging.getLogger("lmdsurv.data.clinical")

# ----------------------------------------------------------------------------- constants
PARTITIONS: dict[str, str] = {"sample": "set1", "honest_broker": "set2"}
PARTITION_KEYS: dict[str, str] = {"sample": "sample", "honest_broker": "hb", "combined": "combined"}

FORMS_USED = ("A0", "A1", "I1", "TA", "LE", "IM", "QZ", "Q2", "O1", "TF", "T1", "F1", "F2", "DS")

# Option codes taken from the data dictionary.
YES, NO = 2, 1
TA_BASELINE, TA_POST = 1, 2
VITAL_ALIVE, VITAL_DEAD, VITAL_LOST, VITAL_DEAD_DATE_UNKNOWN = 1, 2, 3, 9
DS_REASON = {1: "withdrawal", 2: "death", 3: "lost_to_follow_up", 88: "other"}
RACE_FLAGS: tuple[tuple[str, int, str], ...] = (
    # (A0 field, collapsed race code in the A0E10 coding, label)
    ("a0e19", 1, "American Indian or Alaska Native"),
    ("a0e20", 2, "Asian"),
    ("a0e21", 3, "Black or African American"),
    ("a0e22", 4, "Native Hawaiian or other Pacific Islander"),
    ("a0e23", 5, "White"),
)
RACE_UNKNOWN_FLAG = "a0e24"
RACE_MULTIPLE = 6
STAGE_LABELS = {1: "IIB", 2: "IIIA", 3: "IIIB", 4: "IV"}

# Two death-day sources agreeing within this many days are treated as consistent.
DEATH_DAY_TOLERANCE_DAYS = 7
# A documented alive contact later than the death day by more than this is a contradiction.
ALIVE_AFTER_DEATH_TOLERANCE_DAYS = 7

# Physiologically / logistically plausible ranges; values outside are set to NaN and flagged.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "age": (18.0, 100.0),
    "rt_fractions": (1.0, 70.0),
    "rt_dose_gy": (1.0, 100.0),
    "rt_duration_days": (0.0, 120.0),
    "scan_interval_days": (1.0, 400.0),
    "weight_kg": (25.0, 250.0),
    "height_cm": (120.0, 220.0),
}


# ----------------------------------------------------------------------------- dictionary
@dataclass
class VariableInfo:
    """One variable of the flattened data dictionary."""

    form: str
    name: str
    label: str
    dtype: str | None = None
    options: dict[str, str] = field(default_factory=dict)


def parse_data_dictionary(path: Path) -> dict[str, dict[str, VariableInfo]]:
    """Parse the flattened data dictionary into ``{form: {variable (lower case): info}}``.

    The file consists of ``FORM <code>`` banner lines followed by ``key=value`` records
    separated by ``|``; option rows that continue a list variable carry only an option code
    and description.
    """
    forms: dict[str, dict[str, VariableInfo]] = {}
    current_form: str | None = None
    current_var: VariableInfo | None = None
    banner = re.compile(r"^=+\s*FORM\s+(\S+)\s*=+\s*$")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            m = banner.match(line)
            if m:
                current_form = m.group(1)
                current_var = None
                if current_form != "Form":
                    forms.setdefault(current_form, {})
                continue
            if current_form is None or current_form == "Form" or not line.strip():
                continue
            parts: dict[str, str] = {}
            for chunk in line.split(" | "):
                if "=" in chunk:
                    key, value = chunk.split("=", 1)
                    parts[key.strip()] = value.strip()
            if "Variable Name" in parts:
                name = parts["Variable Name"].lower()
                current_var = VariableInfo(
                    form=current_form,
                    name=name,
                    label=parts.get("Variable Label", "").lstrip('"').strip(),
                    dtype=parts.get("Data Type"),
                )
                forms[current_form][name] = current_var
            if "Option Code" in parts and current_var is not None:
                current_var.options[parts["Option Code"]] = parts.get("Option Description", "")
    return forms


class Dictionary:
    """Lookup helper over the parsed data dictionary with label assertions."""

    def __init__(self, forms: dict[str, dict[str, VariableInfo]]) -> None:
        self.forms = forms

    @classmethod
    def from_file(cls, path: Path) -> "Dictionary":
        return cls(parse_data_dictionary(path))

    def info(self, form: str, var: str) -> VariableInfo | None:
        return self.forms.get(form, {}).get(var.lower())

    def label(self, form: str, var: str) -> str:
        info = self.info(form, var)
        return info.label if info else "(not in data dictionary)"

    def require(self, form: str, var: str, *expect: str) -> VariableInfo:
        """Return the variable info and check that its label contains every ``expect`` token."""
        info = self.info(form, var)
        if info is None:
            raise KeyError(f"{form}.{var} is not described in the data dictionary")
        label = info.label.upper()
        missing = [tok for tok in expect if tok.upper() not in label]
        if missing:
            raise ValueError(f"{form}.{var} label {info.label!r} does not contain {missing}")
        return info

    def find(self, form: str, pattern: str) -> list[VariableInfo]:
        """All variables of ``form`` whose label matches the regular expression ``pattern``."""
        rx = re.compile(pattern, re.IGNORECASE)
        return [v for v in self.forms.get(form, {}).values() if rx.search(v.label)]


# ----------------------------------------------------------------------------- form loading
def _read_form(directory: Path, form: str) -> pd.DataFrame:
    """Read one form CSV with lower-case column names; F2 columns are renamed to the F1 scheme."""
    path = directory / f"{form}.csv"
    if not path.exists():
        log.warning("form %s missing in %s", form, directory)
        return pd.DataFrame({"cn": pd.Series(dtype="int64")})
    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        log.warning("form %s in %s is empty", form, directory)
        return pd.DataFrame({"cn": pd.Series(dtype="int64")})
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "cn" not in df.columns:
        raise ValueError(f"{path} has no case-number column 'cn'")
    df["cn"] = pd.to_numeric(df["cn"], errors="coerce").astype("Int64")
    df = df[df["cn"].notna()].copy()
    df["cn"] = df["cn"].astype("int64")
    return df


def load_forms(paths: Paths) -> dict[str, dict[str, pd.DataFrame]]:
    """Load every form used by the curation for both partitions: ``{partition: {form: df}}``."""
    dirs = {"sample": paths.forms_sample, "honest_broker": paths.forms_honest_broker}
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for part, directory in dirs.items():
        out[part] = {form: _read_form(directory, form) for form in FORMS_USED}
        log.info("loaded %s forms from %s (%d registered)", part, directory, len(out[part]["A0"]))
    return out


def _num(s: pd.Series | Any) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column or an all-NaN series when the column is absent."""
    if name in df.columns:
        return _num(df[name])
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _collapse_last(df: pd.DataFrame, order_cols: Iterable[str]) -> pd.DataFrame:
    """One row per ``cn``: the most recently completed form, gaps filled from earlier forms."""
    if df.empty:
        return df.set_index("cn")
    keys = [c for c in order_cols if c in df.columns]
    sort_frame = df.copy()
    for c in keys:
        sort_frame[c] = _num(sort_frame[c])
    sort_frame = sort_frame.sort_values(["cn", *keys], na_position="first", kind="mergesort")
    return sort_frame.groupby("cn", sort=True).last()


# ----------------------------------------------------------------------------- covariates
def collapse_race(a0: pd.DataFrame) -> pd.Series:
    """Collapse the A0 race check-boxes to one code (A0E10 coding); unknown/none -> NaN."""
    flags = pd.DataFrame({code: _col(a0, var).eq(YES) for var, code, _ in RACE_FLAGS}, index=a0.index)
    n_yes = flags.sum(axis=1)
    single = flags.idxmax(axis=1).astype("float64")
    race = pd.Series(np.nan, index=a0.index, dtype="float64")
    race[n_yes == 1] = single[n_yes == 1]
    race[n_yes > 1] = float(RACE_MULTIPLE)
    return race


def parse_stage_text(text: Any) -> float:
    """Map a free-text 'other' clinical stage to the ordinal code (1 IIB, 2 IIIA, 3 IIIB, 4 IV).

    Ambiguous entries (for example a bare 'stage 3') return NaN.
    """
    if not isinstance(text, str) or not text.strip():
        return math.nan
    t = text.upper().replace(" ", "")
    if re.search(r"(STAGE)?IV\b|M1", t):
        return 4.0
    if re.search(r"IIIB|N3|T4N[23]", t):
        return 3.0
    if re.search(r"IIIA|N2M0", t):
        return 2.0
    if re.search(r"IIB", t):
        return 1.0
    return math.nan


def _plausible(values: pd.Series, slot: str, qc: pd.Series) -> pd.Series:
    lo, hi = PLAUSIBLE_RANGES[slot]
    bad = values.notna() & ((values < lo) | (values > hi))
    if bad.any():
        qc.loc[bad[bad].index] = qc.loc[bad[bad].index] + f"{slot}_implausible;"
    return values.where(~bad)


def _pet_sections(dic: Dictionary, form: str) -> dict[str, dict[str, list[str]]]:
    """SUVmax / SUVpeak fields of a PET read form split into the pre (1) and post (2) sections."""
    out: dict[str, dict[str, list[str]]] = {"pre": {"suvmax": [], "suvpeak": []},
                                             "post": {"suvmax": [], "suvpeak": []}}
    rx = re.compile(r"ASSESS(?:MENT)?\s*(1|2)\b.*SUV\s*(MAX|PEAK)", re.IGNORECASE)
    for info in dic.forms.get(form, {}).values():
        m = rx.search(info.label)
        if not m:
            continue
        visit = "pre" if m.group(1) == "1" else "post"
        kind = "suvmax" if m.group(2).upper() == "MAX" else "suvpeak"
        out[visit][kind].append(info.name)
    return out


def pet_read_summary(df: pd.DataFrame, dic: Dictionary, form: str, prefix: str) -> pd.DataFrame:
    """Per-patient form-level SUVmax / SUVpeak from a PET read form (IM, QZ or Q2).

    Each form records a visit (``<p>e5``: 1 pre-treatment, 2 post-treatment) and site-wise
    SUV values in the matching assessment section. The form-level value is the maximum over
    sites; repeated reads of the same visit are summarised by their median.
    """
    p = form.lower()
    tp_col = f"{p}e5"
    sections = _pet_sections(dic, form)
    cols: dict[str, pd.Series] = {}
    if df.empty or tp_col not in df.columns:
        return pd.DataFrame(index=pd.Index([], name="cn"))
    tp = _col(df, tp_col)
    for visit, code in (("pre", 1), ("post", 2)):
        rows = df[tp == code]
        for kind in ("suvmax", "suvpeak"):
            fields = [f for f in sections[visit][kind] if f in rows.columns]
            if not fields or rows.empty:
                cols[f"{prefix}_{visit}_{kind}"] = pd.Series(dtype="float64")
                continue
            per_form = rows[fields].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True)
            per_form = per_form.groupby(rows["cn"]).median()
            cols[f"{prefix}_{visit}_{kind}"] = per_form
        cols[f"{prefix}_{visit}_n_reads"] = rows.groupby("cn").size().astype("float64")
    return pd.DataFrame(cols).rename_axis("cn")


def build_clinical(forms: Mapping[str, Mapping[str, pd.DataFrame]], dic: Dictionary) -> pd.DataFrame:
    """Assemble the per-case clinical table across both partitions."""
    _check_dictionary(dic)
    frames = []
    for part, f in forms.items():
        frames.append(_build_partition(part, f, dic))
    clinical = pd.concat(frames, ignore_index=True)
    dup = clinical["cn"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"case numbers registered in both partitions: {sorted(clinical.loc[dup, 'cn'].unique())}")
    clinical = clinical.sort_values("cn", kind="mergesort").reset_index(drop=True)
    for slot in CLINICAL_SLOTS:
        clinical[slot] = pd.to_numeric(clinical[slot], errors="coerce").astype("float64")
        clinical[f"{slot}_missing"] = clinical[slot].isna().astype("int8")
    return clinical


def _check_dictionary(dic: Dictionary) -> None:
    """Fail early when a mapped field does not carry the expected dictionary label."""
    checks = [
        ("A0", "entryage", "AGE"), ("A0", "a0e11", "GENDER"), ("A0", "a0e9", "ETHNIC"),
        ("A0", "a0e19", "RACE", "AMERICAN INDIAN"), ("A0", "a0e20", "RACE", "ASIAN"),
        ("A0", "a0e21", "RACE", "BLACK"), ("A0", "a0e22", "RACE", "HAWAIIAN"),
        ("A0", "a0e23", "RACE", "WHITE"), ("A0", "a0e24", "RACE", "UNKNOWN"),
        ("I1", "i1e5", "PERFORMANCE STATUS"), ("I1", "i1e6", "CLINICAL STAGE"),
        ("I1", "i1e2", "WEIGHT"), ("O1", "o1e50", "HISTOLOGY"), ("O1", "o1e2", "STAGE"),
        ("TF", "tfe1", "CHEMOTHERAPY COMPLETED"), ("T1", "t1e1", "RADIOTHERAPY COMMENCE"),
        ("T1", "t1e2d", "FIRST TREATMENT"), ("T1", "t1e3d", "LAST TREATMENT"),
        ("T1", "t1e12", "FRACTIONS", "GROSS TUMOR"), ("T1", "t1e13", "DOSE", "GROSS TUMOR"),
        ("TA", "tae1", "TIME POINT"), ("TA", "tae3", "PET IMAGING COMPLETED"),
        ("TA", "tae7d", "DATE OF PET IMAGING"), ("TA", "tae15", "WEIGHT"), ("TA", "tae16", "HEIGHT"),
        ("LE", "lee3", "PRE-RT", "AVAILABLE"), ("LE", "lee4", "PRE-RT", "MAX SUV"),
        ("LE", "lee5", "PRE-RT", "PEAK SUV"), ("LE", "lee6", "PRE-RT", "HYPERMETABOLIC"),
        ("LE", "lee7", "PRE-RT", "TOTAL METABOLIC"), ("LE", "lee9", "POST-RT", "AVAILABLE"),
        ("LE", "lee10", "POST-RT", "MAX SUV"), ("LE", "lee11", "POST-RT", "PEAK SUV"),
        ("LE", "lee12", "POST-RT", "HYPERMETABOLIC"), ("LE", "lee14", "POST-RT", "TOTAL METABOLIC"),
        ("F1", "f1e1d", "LAST CLINICAL ASSESSMENT"), ("F1", "f1e2", "VITAL STATUS"),
        ("F1", "f1e3d", "LAST CONTACT OR DEATH"), ("F2", "f2e2", "VITAL STATUS"),
        ("DS", "dse3", "REASON"), ("DS", "dse2d", "DISCONTINUATION"),
    ]
    for form, var, *tokens in checks:
        dic.require(form, var, *tokens)


def _build_partition(part: str, f: Mapping[str, pd.DataFrame], dic: Dictionary) -> pd.DataFrame:
    a0 = f["A0"].drop_duplicates("cn", keep="last").set_index("cn").sort_index()
    idx = a0.index
    out = pd.DataFrame(index=idx)
    out["patient_id"] = [patient_id_from_case(c) for c in idx]
    out["partition"] = part
    qc = pd.Series("", index=idx, dtype="object")

    # --- A0 registration
    out["age"] = _plausible(_col(a0, "entryage"), "age", qc)
    out["sex"] = _col(a0, "a0e11").where(lambda s: s.isin([1, 2]))
    out["race"] = collapse_race(a0)
    out["ethnicity"] = _col(a0, "a0e9").where(lambda s: s.isin([1, 2]))
    out["smoking"] = np.nan  # no smoking field is released in any form

    # --- I1 initial evaluation
    i1 = _collapse_last(f["I1"], ["i1e86d", "rec"]).reindex(idx)
    out["has_i1"] = pd.Series(idx.isin(f["I1"]["cn"]), index=idx).astype("int8")
    ecog = _col(i1, "i1e5")
    out["ecog"] = ecog.where(ecog.between(0, 4))
    stage_raw = _col(i1, "i1e6")
    stage = stage_raw.where(stage_raw.isin([1, 2, 3]))
    other = stage_raw.eq(4)
    if "i1e7" in i1.columns:
        stage[other] = i1.loc[other, "i1e7"].map(parse_stage_text)
    out["clinical_stage"] = stage
    out["i1_stage_code"] = stage_raw
    out["i1_stage_other_text"] = i1["i1e7"].astype("object") if "i1e7" in i1.columns else None
    out["weight_kg"] = _plausible(_col(i1, "i1e2"), "weight_kg", qc)

    # --- O1 upstaging form: histology and PET-informed stage
    o1 = _collapse_last(f["O1"], ["o1e54d", "rec"]).reindex(idx)
    hist = _col(o1, "o1e50")
    out["histology"] = hist.where(hist.between(1, 8))
    out["o1_upstaged"] = _col(o1, "o1e1").map(lambda v: np.nan if pd.isna(v) or v == 9 else float(v >= 2))
    out["o1_stage"] = _col(o1, "o1e2").where(lambda s: s.between(1, 4))

    # --- TF chemotherapy summary
    tf = _collapse_last(f["TF"], ["tfe44d", "rec"]).reindex(idx)
    tfe1 = _col(tf, "tfe1")
    out["chemo_completed"] = tfe1.map({1: 0.0, 2: 0.0, 3: 1.0})
    out["chemo_initiated"] = tfe1.map({1: 0.0, 2: 1.0, 3: 1.0})

    # --- T1 radiotherapy summary
    t1 = _collapse_last(f["T1"], ["t1e47d", "rec"]).reindex(idx)
    t1e1 = _col(t1, "t1e1")
    commenced = t1e1.map({NO: 0.0, YES: 1.0})
    out["rt_commenced"] = commenced
    fractions = _col(t1, "t1e12")
    dose = _col(t1, "t1e13")
    not_given = commenced.eq(0.0)
    fractions[not_given & fractions.isna()] = 0.0
    dose[not_given & dose.isna()] = 0.0
    given = commenced.eq(1.0)
    fractions[given] = _plausible(fractions[given], "rt_fractions", qc)
    dose[given] = _plausible(dose[given], "rt_dose_gy", qc)
    out["rt_fractions"] = fractions
    out["rt_dose_gy"] = dose
    out["rt_start_day"] = _col(t1, "t1e2d")
    out["rt_end_day"] = _col(t1, "t1e3d")
    out["rt_duration_days"] = _plausible(out["rt_end_day"] - out["rt_start_day"], "rt_duration_days", qc)
    out["chemo_start_day"] = _first_day(tf, [c for c in tf.columns if re.fullmatch(r"tfe(4|12|20|28|36)d", c)])

    # --- TA PET technical form
    ta = f["TA"]
    for visit, code in (("pre", TA_BASELINE), ("post", TA_POST)):
        rows = ta[_col(ta, "tae1").eq(code)]
        rows = _collapse_last(rows, ["tae53d", "rec"]).reindex(idx)
        completed = _col(rows, "tae3").eq(YES)
        out[f"ta_{visit}_form"] = rows["tae1"].notna().astype("int8") if "tae1" in rows else 0
        out[f"{visit}_pet_completed"] = completed.astype("int8")
        out[f"{visit}_pet_day"] = _col(rows, "tae7d").where(completed)
        out[f"{visit}_weight_kg"] = _plausible(_col(rows, "tae15").where(completed), "weight_kg", qc)
        out[f"{visit}_height_cm"] = _plausible(_col(rows, "tae16").where(completed), "height_cm", qc)
        out[f"{visit}_glucose"] = _col(rows, "tae14").where(completed)
    out["both_pet_completed"] = (out["pre_pet_completed"] & out["post_pet_completed"]).astype("int8")
    raw_interval = out["post_pet_day"] - out["pre_pet_day"]
    out["scan_interval_raw_days"] = raw_interval
    out["scan_interval_days"] = _plausible(raw_interval, "scan_interval_days", qc)
    out["height_cm"] = out["pre_height_cm"].fillna(out["post_height_cm"])

    # --- LE lesion evaluation (core-lab contouring)
    le = _collapse_last(f["LE"], ["lee19d", "lee2d", "rec"]).reindex(idx)
    out["le_form"] = pd.Series(idx.isin(f["LE"]["cn"]), index=idx).astype("int8")
    pre_rev = _col(le, "lee3").eq(YES)
    post_rev = _col(le, "lee9").eq(YES)
    out["le_pre_review"] = pre_rev.astype("int8")
    out["le_post_review"] = post_rev.astype("int8")
    le_map = {
        "pre": {"suvmax": "lee4", "suvpeak": "lee5", "n_lesions": "lee6", "mtv": "lee7", "primary_mtv": "lee8"},
        "post": {"suvmax": "lee10", "suvpeak": "lee11", "n_lesions": "lee12", "n_new_lesions": "lee13",
                 "mtv": "lee14", "primary_mtv": "lee15", "new_mtv": "lee16"},
    }
    for visit, fields in le_map.items():
        mask = pre_rev if visit == "pre" else post_rev
        for name, var in fields.items():
            out[f"le_{visit}_{name}"] = _col(le, var).where(mask)

    # --- IM local reads, QZ / Q2 core reads
    for form, prefix in (("IM", "im"), ("QZ", "qz"), ("Q2", "q2")):
        summary = pet_read_summary(f[form], dic, form, prefix).reindex(idx)
        for c in summary.columns:
            out[c] = summary[c]

    # --- A1 case-status annotations
    a1 = f["A1"]
    inel = a1[_col(a1, "a1e3").eq(2)]["cn"] if "a1e3" in a1.columns else pd.Series(dtype="int64")
    out["a1_ineligible"] = pd.Series(idx.isin(inel), index=idx).astype("int8")

    out["qc_flags"] = qc.str.rstrip(";")
    out = out.reset_index().rename(columns={"index": "cn"})
    ordered = ["patient_id", "cn", "partition", *CLINICAL_SLOTS]
    return out[ordered + [c for c in out.columns if c not in ordered]]


def _first_day(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").min(axis=1, skipna=True)


# ----------------------------------------------------------------------------- endpoint
ENDPOINT_HIERARCHY = (
    "1. Death status: a follow-up form (F1/F2) with vital status 'Dead' or 'Dead, date of death "
    "unknown', or an end-of-study form (DS) with primary discontinuation reason 'Death', defines "
    "an event.",
    "2. Death day: the earliest follow-up-form death day (F1/F2 'date of last contact or death' on "
    "death records) and the DS discontinuation day for death are compared; when they agree within "
    f"{DEATH_DAY_TOLERANCE_DAYS} days the earliest is used, otherwise the follow-up-form day is used "
    "and the case is flagged as unresolved.",
    "3. Censoring: without a recorded death the case is censored at the latest follow-up/contact day "
    "across forms (F1/F2 'date of last clinical assessment' and 'date of last contact or death'; DS "
    "discontinuation day only for participant withdrawal).",
    "4. Contradictions are flagged; documented alive contact after a recorded death (beyond "
    f"{ALIVE_AFTER_DEATH_TOLERANCE_DAYS} days), a death without a death day, inconsistent death days "
    "and the absence of any follow-up information leave the endpoint unresolved "
    "(endpoint_resolved = 0).",
)


def _stack_followup(forms: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack F1 and F2 follow-up records into a common schema."""
    parts = []
    for form in ("F1", "F2"):
        df = forms[form]
        if df.empty:
            continue
        p = form.lower()
        parts.append(pd.DataFrame({
            "cn": df["cn"].astype("int64"),
            "form": form,
            "vital": _col(df, f"{p}e2"),
            "assess_day": _col(df, f"{p}e1d"),
            "contact_day": _col(df, f"{p}e3d"),
            "cause": _col(df, f"{p}e4"),
        }))
    if not parts:
        return pd.DataFrame(columns=["cn", "form", "vital", "assess_day", "contact_day", "cause"])
    return pd.concat(parts, ignore_index=True)


def build_endpoints(forms: Mapping[str, Mapping[str, pd.DataFrame]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile overall survival per registered case.

    Returns the endpoint table and a long-format conflict listing.
    """
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for part, f in forms.items():
        registered = sorted(f["A0"]["cn"].astype("int64").unique())
        fu = _stack_followup(f)
        ds = _collapse_last(f["DS"], ["dse10d", "rec"]) if not f["DS"].empty else pd.DataFrame()
        fu_by_cn = {cn: g for cn, g in fu.groupby("cn")}
        for cn in registered:
            g = fu_by_cn.get(cn, fu.iloc[0:0])
            d = ds.loc[cn] if cn in ds.index else None
            rec, conf = _reconcile_case(int(cn), part, g, d)
            rows.append(rec)
            conflicts.extend(conf)
    endpoints = pd.DataFrame(rows).sort_values("cn", kind="mergesort").reset_index(drop=True)
    conflict_df = pd.DataFrame(conflicts, columns=["patient_id", "cn", "partition", "flag", "resolved", "detail"])
    return endpoints, conflict_df


def _reconcile_case(cn: int, part: str, g: pd.DataFrame, ds: pd.Series | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = patient_id_from_case(cn)
    flags: dict[str, bool] = {
        "flag_death_day_missing": False,
        "flag_death_day_discrepancy": False,
        "flag_alive_contact_after_death": False,
        "flag_assessment_after_death": False,
        "flag_ds_reason_conflict": False,
        "flag_ds_death_not_in_followup": False,
        "flag_ds_after_last_contact": False,
        "flag_no_followup": False,
    }
    details: list[tuple[str, bool, str]] = []

    dead_rows = g[g["vital"].isin([VITAL_DEAD, VITAL_DEAD_DATE_UNKNOWN])]
    alive_rows = g[g["vital"].isin([VITAL_ALIVE, VITAL_LOST])]
    fu_dead = not dead_rows.empty
    fu_death_day = float(dead_rows.loc[dead_rows["vital"].eq(VITAL_DEAD), "contact_day"].min()) if fu_dead else math.nan

    ds_reason_code = float(_num(pd.Series([ds.get("dse3") if ds is not None else np.nan])).iloc[0])
    ds_reason = DS_REASON.get(int(ds_reason_code), "unknown") if not math.isnan(ds_reason_code) else (
        "completed" if ds is not None and float(_num(pd.Series([ds.get("dse1")])).iloc[0]) == 1 else "none")
    ds_day = float(_num(pd.Series([ds.get("dse2d") if ds is not None else np.nan])).iloc[0])
    ds_dead = ds_reason == "death"

    has_followup = not g.empty
    contact_days = pd.concat([g["assess_day"], g["contact_day"]]).dropna()
    fu_last_day = float(contact_days.max()) if not contact_days.empty else math.nan
    alive_days = pd.concat([alive_rows["assess_day"], alive_rows["contact_day"]]).dropna()
    last_alive_day = float(alive_days.max()) if not alive_days.empty else math.nan

    event = int(fu_dead or ds_dead)
    death_day = math.nan
    death_source = ""
    if event:
        if fu_dead and ds_dead and not math.isnan(fu_death_day) and not math.isnan(ds_day):
            if abs(fu_death_day - ds_day) <= DEATH_DAY_TOLERANCE_DAYS:
                death_day = min(fu_death_day, ds_day)
                death_source = "F1/F2+DS"
                if fu_death_day != ds_day:
                    details.append(("death_day_minor_difference", True,
                                    f"follow-up death day {fu_death_day:.0f} vs DS {ds_day:.0f}; earliest used"))
            else:
                death_day = fu_death_day
                death_source = "F1/F2"
                flags["flag_death_day_discrepancy"] = True
                details.append(("death_day_discrepancy", False,
                                f"follow-up death day {fu_death_day:.0f} vs DS {ds_day:.0f}"))
        elif fu_dead and not math.isnan(fu_death_day):
            death_day = fu_death_day
            death_source = "F1/F2"
        elif ds_dead and not math.isnan(ds_day):
            death_day = ds_day
            death_source = "DS"
            if has_followup:
                flags["flag_ds_death_not_in_followup"] = True
                details.append(("ds_death_not_in_followup", True,
                                f"DS records death at day {ds_day:.0f}; follow-up forms never record death"))
        if math.isnan(death_day):
            flags["flag_death_day_missing"] = True
            details.append(("death_day_missing", False, "death recorded without a usable death day"))
        if fu_dead and ds is not None and not ds_dead and ds_reason not in ("none",):
            flags["flag_ds_reason_conflict"] = True
            details.append(("ds_reason_conflict", True,
                            f"follow-up forms record death but DS reason is '{ds_reason}'; death retained"))
        if not math.isnan(death_day):
            if not math.isnan(last_alive_day) and last_alive_day > death_day + ALIVE_AFTER_DEATH_TOLERANCE_DAYS:
                flags["flag_alive_contact_after_death"] = True
                details.append(("alive_contact_after_death", False,
                                f"alive/lost contact at day {last_alive_day:.0f} after death day {death_day:.0f}"))
            late = dead_rows["assess_day"].dropna()
            late = late[late > death_day]
            if not late.empty:
                flags["flag_assessment_after_death"] = True
                details.append(("assessment_after_death", True,
                                f"death form lists last clinical assessment day {late.max():.0f} after death "
                                f"day {death_day:.0f}; death day retained"))

    last_contact_day = fu_last_day
    censor_source = "F1/F2" if not math.isnan(fu_last_day) else ""
    if ds is not None and ds_reason == "withdrawal" and not math.isnan(ds_day):
        if math.isnan(last_contact_day) or ds_day > last_contact_day:
            last_contact_day = ds_day
            censor_source = "DS_withdrawal"
    if ds is not None and ds_reason == "lost_to_follow_up" and not math.isnan(ds_day) and (
            math.isnan(fu_last_day) or ds_day > fu_last_day):
        flags["flag_ds_after_last_contact"] = True
        details.append(("ds_lost_after_last_contact", True,
                        f"DS lost-to-follow-up day {ds_day:.0f} later than last documented contact "
                        f"{fu_last_day:.0f}; not used as a contact day"))
    if event and not math.isnan(death_day):
        last_contact_day = death_day if math.isnan(last_contact_day) else max(last_contact_day, death_day)

    if not has_followup and not ds_dead:
        flags["flag_no_followup"] = True
        details.append(("no_followup", censor_source == "DS_withdrawal",
                        "no F1/F2 follow-up form" + (" (censored at DS withdrawal)" if censor_source else "")))

    if event:
        os_days = death_day
        source = f"death:{death_source}" if death_source else "death:undated"
    else:
        os_days = last_contact_day
        source = f"censored:{censor_source}" if censor_source else "unavailable"

    unresolved = (flags["flag_death_day_missing"] or flags["flag_death_day_discrepancy"]
                  or flags["flag_alive_contact_after_death"] or math.isnan(os_days))
    rec: dict[str, Any] = {
        "patient_id": pid,
        "cn": cn,
        "partition": part,
        "os_days": os_days,
        "os_event": event,
        "last_contact_day": last_contact_day,
        "death_day": death_day,
        "followup_last_day": fu_last_day,
        "endpoint_source": source,
        "has_followup": int(has_followup),
        "n_followup_forms": int(len(g)),
        "followup_dead": int(fu_dead),
        "ds_reason": ds_reason,
        "ds_day": ds_day,
        "endpoint_resolved": int(not unresolved),
        **{k: int(v) for k, v in flags.items()},
        "conflicts": "; ".join(f"{name}: {txt}" for name, _, txt in details),
    }
    conf = [{"patient_id": pid, "cn": cn, "partition": part, "flag": name, "resolved": int(res), "detail": txt}
            for name, res, txt in details]
    return rec, conf


# ----------------------------------------------------------------------------- descriptive counts
def _pct(n: float, d: float) -> float:
    return float(round(100.0 * n / d, 1)) if d else math.nan


def _quant(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"n": 0, "median": math.nan, "q1": math.nan, "q3": math.nan, "min": math.nan, "max": math.nan}
    return {"n": int(s.size), "median": float(s.median()), "q1": float(s.quantile(0.25)),
            "q3": float(s.quantile(0.75)), "min": float(s.min()), "max": float(s.max())}


def describe_partition(cl: pd.DataFrame, ep: pd.DataFrame) -> dict[str, Any]:
    """Form-level descriptive counts for one partition (or the combined cohort)."""
    n = int(len(cl))
    out: dict[str, Any] = {"n_registered": n}
    fol = ep[ep["has_followup"] == 1]
    out["n_followed"] = int(len(fol))
    out["pct_followed"] = _pct(len(fol), n)
    out["n_dead"] = int(fol["followup_dead"].sum())
    out["pct_dead"] = _pct(out["n_dead"], len(fol))
    out["n_events_endpoint"] = int(ep["os_event"].sum())
    out["n_endpoint_resolved"] = int(ep["endpoint_resolved"].sum())
    out["n_endpoint_conflict_cases"] = int((ep["conflicts"].str.len() > 0).sum())
    for key, col in (("pet_pre", "pre_pet_completed"), ("pet_post", "post_pet_completed"),
                     ("pet_both", "both_pet_completed"), ("le_pre", "le_pre_review"),
                     ("le_post", "le_post_review")):
        out[f"n_{key}"] = int(cl[col].sum())
        out[f"pct_{key}"] = _pct(out[f"n_{key}"], n)
    out["n_sex_known"] = int(cl["sex"].notna().sum())
    out["n_male"] = int((cl["sex"] == 1).sum())
    out["pct_male"] = _pct(out["n_male"], n)
    out["n_female"] = int((cl["sex"] == 2).sum())
    age = cl["age"].dropna()
    out["age_n"] = int(age.size)
    out["age_mean"] = float(age.mean()) if age.size else math.nan
    out["age_sd"] = float(age.std(ddof=1)) if age.size > 1 else math.nan
    out["age_median"] = float(age.median()) if age.size else math.nan
    i1 = cl[cl["has_i1"] == 1]
    out["n_i1"] = int(len(i1))
    for v in (0, 1, 2):
        out[f"n_ecog{v}"] = int((i1["ecog"] == v).sum())
        out[f"pct_ecog{v}"] = _pct(out[f"n_ecog{v}"], len(i1))
    for code, lab in ((1, "iib"), (2, "iiia"), (3, "iiib"), (4, "other")):
        out[f"n_stage_{lab}"] = int((i1["i1_stage_code"] == code).sum())
        out[f"pct_stage_{lab}"] = _pct(out[f"n_stage_{lab}"], len(i1))
    for code, lab in RACE_LABEL_KEYS.items():
        out[f"n_race_{lab}"] = int((cl["race"] == code).sum())
    out["n_race_unknown"] = int(cl["race"].isna().sum())
    out["n_hispanic"] = int((cl["ethnicity"] == 1).sum())
    out["n_chemo_completed"] = int((cl["chemo_completed"] == 1).sum())
    out["n_chemo_known"] = int(cl["chemo_completed"].notna().sum())
    out["n_rt_commenced"] = int((cl["rt_commenced"] == 1).sum())
    out["n_histology_known"] = int(cl["histology"].notna().sum())
    pet = {}
    for visit in ("pre", "post"):
        for m in ("suvmax", "suvpeak", "n_lesions", "mtv"):
            pet[f"{visit}_{m}"] = _quant(cl[f"le_{visit}_{m}"])
    out["pet"] = pet
    out["followup_days"] = _quant(fol["followup_last_day"])
    out["death_days"] = _quant(ep.loc[ep["os_event"] == 1, "death_day"])
    out["os_days"] = _quant(ep["os_days"])
    out["scan_interval_days"] = _quant(cl.loc[cl["both_pet_completed"] == 1, "scan_interval_days"])
    out["rt_duration_days"] = _quant(cl["rt_duration_days"])
    out["rt_dose_gy"] = _quant(cl.loc[cl["rt_commenced"] == 1, "rt_dose_gy"])
    out["slot_missing"] = {s: int(cl[s].isna().sum()) for s in CLINICAL_SLOTS}
    return out


RACE_LABEL_KEYS = {1.0: "aian", 2.0: "asian", 3.0: "black", 4.0: "nhpi", 5.0: "white", 6.0: "multiple"}


def form_counts(clinical: pd.DataFrame, endpoints: pd.DataFrame) -> dict[str, Any]:
    """Descriptive counts for each partition and the combined cohort."""
    result: dict[str, Any] = {}
    for part in ("sample", "honest_broker"):
        result[PARTITION_KEYS[part]] = describe_partition(
            clinical[clinical["partition"] == part], endpoints[endpoints["partition"] == part])
    result["combined"] = describe_partition(clinical, endpoints)
    result["generated"] = time.time()
    return result


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# ----------------------------------------------------------------------------- driver
def output_paths(paths: Paths) -> dict[str, Path]:
    d = paths.derived
    return {
        "clinical": d / "clinical.parquet",
        "endpoints": d / "endpoints.parquet",
        "conflicts": d / "endpoint_conflicts.csv",
        "counts": d / "form_counts.json",
    }


def input_files(paths: Paths) -> list[Path]:
    files = [paths.data / "clinical" / "data_dictionary.txt"]
    for directory in (paths.forms_sample, paths.forms_honest_broker):
        files.extend(directory / f"{form}.csv" for form in FORMS_USED)
    return [f for f in files if f.exists()]


def is_up_to_date(paths: Paths) -> bool:
    outs = list(output_paths(paths).values())
    if not all(p.exists() for p in outs):
        return False
    newest_input = max((p.stat().st_mtime for p in input_files(paths)), default=0.0)
    module_mtime = Path(__file__).stat().st_mtime
    return min(p.stat().st_mtime for p in outs) >= max(newest_input, module_mtime)


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(paths: Paths | None = None, force: bool = False) -> dict[str, Any]:
    """Run the full curation; returns the descriptive counts."""
    paths = (paths or get_paths()).ensure()
    outs = output_paths(paths)
    status = StatusWriter("clinical", total=4, directory=paths.status)
    try:
        if not force and is_up_to_date(paths):
            log.info("clinical outputs are up to date; use --force to recompute")
            counts = json.loads(outs["counts"].read_text())
            status.set(done=4, message="up to date")
            status.finish()
            return counts
        dic = Dictionary.from_file(paths.data / "clinical" / "data_dictionary.txt")
        forms = load_forms(paths)
        status.step(message="forms loaded")
        clinical = build_clinical(forms, dic)
        status.step(message=f"clinical table: {len(clinical)} cases")
        endpoints, conflicts = build_endpoints(forms)
        missing = set(clinical["cn"]) ^ set(endpoints["cn"])
        if missing:
            raise RuntimeError(f"clinical and endpoint tables disagree on cases {sorted(missing)}")
        status.step(message=f"endpoints: {int(endpoints['os_event'].sum())} events")
        counts = _clean_json(form_counts(clinical, endpoints))
        _atomic_parquet(clinical, outs["clinical"])
        _atomic_parquet(endpoints, outs["endpoints"])
        tmp = outs["conflicts"].with_name(f".{outs['conflicts'].name}.tmp")
        conflicts.to_csv(tmp, index=False)
        os.replace(tmp, outs["conflicts"])
        _atomic_text(json.dumps(counts, indent=1), outs["counts"])
        status.step(message="derived tables written")
        status.set(extra={"n_registered": counts["combined"]["n_registered"],
                          "n_followed": counts["combined"]["n_followed"],
                          "n_dead": counts["combined"]["n_dead"]})
        status.finish(message=f"{len(clinical)} cases, {int(endpoints['os_event'].sum())} deaths")
        return counts
    except Exception as exc:
        status.fail(f"{type(exc).__name__}: {exc}")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="recompute even when outputs are up to date")
    parser.add_argument("--workspace", type=Path, default=None, help="override the workspace root")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    paths = Paths(workspace=args.workspace) if args.workspace else get_paths()
    counts = run(paths, force=args.force)
    c = counts["combined"]
    log.info("registered %d | followed %d | dead among followed %d | baseline PET %d | post PET %d | both %d",
             c["n_registered"], c["n_followed"], c["n_dead"], c["n_pet_pre"], c["n_pet_post"], c["n_pet_both"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
