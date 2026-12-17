"""Cohort assembly: baseline-eligible, landmark-eligible and primary landmark cohorts.

Inputs (``<data>/derived`` unless stated otherwise):

* ``clinical.parquet``  registered patients (``A0``), partition, clinical slots with
  missingness indicators and the form days of the PET visits (``pre_pet_day``,
  ``post_pet_day``; days from the patient base date);
* ``endpoints.parquet`` overall-survival endpoint (``os_days`` from the base date, ``os_event``,
  ``endpoint_resolved``);
* ``visits.parquet``    imaging visit assignment (manifest offset, matched form day and the
  per-patient manifest-to-form day shift);
* ``nifti_index.parquet`` converted PET volumes (quantitative SUV, CT availability);
* ``<crops>/<PatientID>/<visit>/crops.json`` crop manifests.

Definitions (applied in this order; the first failing criterion is the exclusion reason):

``baseline_eligible``
    pretreatment PET series assigned, converted, quantitative (SUV plausible), with CT;
    a pretreatment day that orders the visits; known OS status and time.
``landmark_eligible``
    baseline eligible; post-treatment PET series assigned, converted and quantitative, with
    CT (unless ``--no-post-ct``); a post-treatment day after the pretreatment day; alive and
    under follow-up at the post-treatment scan (``os_days >= L``).
``primary_cohort``
    landmark eligible; region crops present for both visits; clinical slots present; a resolved
    OS endpoint with non-negative residual time.

The landmark ``L`` is the post-treatment scan day (days from the base date), the residual
time is ``os_days - L`` and the residual event equals ``os_event`` (deaths after ``L`` only, by
construction). Visit days use the case-report-form day when it agrees with the imaging
day (manifest offset minus the patient's manifest-to-form shift) within
``DAY_AGREEMENT_DAYS``; otherwise the imaging day is used and the disagreement is flagged.

Outputs: ``derived/cohort.parquet`` (one row per registered patient with all flags,
reasons, landmark quantities and the clinical slots) and ``derived/cohort_flow.json``.

CLI::

    python -m lmdsurv.data.cohort [--require-post-ct | --no-post-ct] [--no-pre-ct]

Both pretreatment and post-treatment CT are required by default (the deep models use CT
crops of both visits); ``--no-post-ct`` relaxes the post-treatment requirement for
sensitivity analyses. ``--require-post-ct`` states the default explicitly.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import CLINICAL_SLOTS, VISITS, Paths, get_paths, normalize_patient_id
from ..status import StatusWriter

log = logging.getLogger("lmdsurv.data.cohort")

SAMPLE = "sample"
HONEST_BROKER = "honest_broker"
PARTITIONS = (SAMPLE, HONEST_BROKER)
#: Summary key for each partition.
PARTITION_KEYS = {SAMPLE: "sample", HONEST_BROKER: "hb"}
#: Maximum disagreement (days) between the form day and the imaging day of a visit.
DAY_AGREEMENT_DAYS = 7.0
STAGES = ("baseline", "landmark", "primary")
CROPS_MANIFEST = "crops.json"


# --------------------------------------------------------------------------- loading
def _read(path: Path, required: bool = True) -> pd.DataFrame | None:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"required table not found: {path}")
        log.warning("table not found: %s", path)
        return None
    return pd.read_parquet(path)


def _bool(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes"}
    return bool(v)


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def crop_status(paths: Paths) -> dict[tuple[str, str], str]:
    """``(patient_id, visit) -> status`` from the crop manifests."""
    out: dict[tuple[str, str], str] = {}
    if not paths.crops.is_dir():
        return out
    for man in paths.crops.glob(f"*/*/{CROPS_MANIFEST}"):
        try:
            with open(man) as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        out[(normalize_patient_id(man.parent.parent.name), man.parent.name)] = str(d.get("status"))
    return out


def global_day_shift(visits: pd.DataFrame | None) -> float:
    """Most frequent manifest-to-form day shift (0 when unknown)."""
    if visits is None or "form_shift_days" not in visits:
        return 0.0
    s = pd.to_numeric(visits["form_shift_days"], errors="coerce").dropna()
    return float(s.mode().iloc[0]) if len(s) else 0.0


# --------------------------------------------------------------------------- visit days
def resolve_visit_day(form_day: Any, matched_form_day: Any, offset_days: Any, shift: Any,
                      fallback_shift: float, tolerance: float = DAY_AGREEMENT_DAYS
                      ) -> tuple[float, str, float]:
    """``(day, source, form_minus_imaging)`` of one visit on the base-date scale.

    ``form_day`` is the case-report-form day, ``matched_form_day`` the form day matched to
    the imaging study, ``offset_days`` the imaging manifest offset and ``shift`` the patient's
    manifest-to-form shift (``fallback_shift`` when unknown).
    """
    form = float(form_day) if _finite(form_day) else (float(matched_form_day) if _finite(matched_form_day)
                                                      else float("nan"))
    img = float("nan")
    if _finite(offset_days):
        img = float(offset_days) - (float(shift) if _finite(shift) else fallback_shift)
    if math.isfinite(form) and math.isfinite(img):
        if abs(form - img) <= tolerance:
            return form, "form", form - img
        return img, "imaging_form_disagree", form - img
    if math.isfinite(form):
        return form, "form_only", float("nan")
    if math.isfinite(img):
        return img, ("imaging_patient_shift" if _finite(shift) else "imaging_global_shift"), float("nan")
    return float("nan"), "unknown", float("nan")


# --------------------------------------------------------------------------- assembly
def assemble_cohort(clinical: pd.DataFrame, endpoints: pd.DataFrame | None, visits: pd.DataFrame | None,
                    nifti: pd.DataFrame | None, crops: Mapping[tuple[str, str], str],
                    require_pre_ct: bool = True, require_post_ct: bool = False) -> pd.DataFrame:
    """One row per registered patient with eligibility flags, reasons and landmark quantities."""
    clin = clinical.copy()
    clin["patient_id"] = clin["patient_id"].map(normalize_patient_id)
    clin = clin.drop_duplicates("patient_id", keep="last").set_index("patient_id")
    ends = None
    if endpoints is not None:
        ends = endpoints.copy()
        ends["patient_id"] = ends["patient_id"].map(normalize_patient_id)
        ends = ends.drop_duplicates("patient_id", keep="last").set_index("patient_id")
    vis: dict[tuple[str, str], pd.Series] = {}
    if visits is not None:
        for _, r in visits.iterrows():
            vis[(normalize_patient_id(r["patient_id"]), str(r["visit"]))] = r
    nif: dict[tuple[str, str], pd.Series] = {}
    if nifti is not None:
        for _, r in nifti.iterrows():
            nif[(normalize_patient_id(r["patient_id"]), str(r["visit"]))] = r
    shift0 = global_day_shift(visits)

    rows: list[dict[str, Any]] = []
    for pid, c in clin.iterrows():
        row: dict[str, Any] = {"patient_id": pid, "cn": int(c["cn"]) if "cn" in c and _finite(c["cn"]) else None,
                               "partition": c.get("partition")}
        e = ends.loc[pid] if ends is not None and pid in ends.index else None
        if row["partition"] not in PARTITIONS and e is not None:
            row["partition"] = e.get("partition")
        row["honest_broker"] = row["partition"] == HONEST_BROKER
        row["os_days"] = float(e["os_days"]) if e is not None and _finite(e.get("os_days")) else float("nan")
        row["os_event"] = float(e["os_event"]) if e is not None and _finite(e.get("os_event")) else float("nan")
        row["endpoint_resolved"] = bool(_bool(e.get("endpoint_resolved"))) if e is not None else False
        row["endpoint_source"] = e.get("endpoint_source") if e is not None else None

        # ---------------------------------------------------------- per-visit imaging
        for visit in VISITS:
            v = vis.get((pid, visit))
            n = nif.get((pid, visit))
            row[f"{visit}_pet_assigned"] = bool(v is not None and isinstance(v.get("pet_series_uid"), str))
            row[f"{visit}_pet_converted"] = bool(n is not None and n.get("status") == "ok")
            row[f"{visit}_pet_quantitative"] = bool(row[f"{visit}_pet_converted"] and _bool(n.get("suv_plausible")))
            row[f"{visit}_has_ct"] = bool(row[f"{visit}_pet_converted"] and _bool(n.get("has_ct")))
            row[f"{visit}_crops"] = crops.get((pid, visit)) == "ok"
            day, source, diff = resolve_visit_day(
                c.get(f"{visit}_pet_day"), v.get("form_day") if v is not None else None,
                v.get("offset_days") if v is not None else None,
                v.get("form_shift_days") if v is not None else None, shift0)
            if not (row[f"{visit}_pet_assigned"] or _finite(c.get(f"{visit}_pet_day"))):
                day, source, diff = float("nan"), "unknown", float("nan")
            row[f"{visit}_day"] = day
            row[f"{visit}_day_source"] = source
            row[f"{visit}_day_form_minus_imaging"] = diff

        # ---------------------------------------------------------- baseline
        reasons_b: list[str] = []
        if not row["pre_pet_assigned"]:
            reasons_b.append("no_pre_pet")
        elif not row["pre_pet_converted"]:
            n = nif.get((pid, "pre"))
            reasons_b.append("pre_pet_not_quantitative" if n is not None else "pre_pet_not_converted")
        elif not row["pre_pet_quantitative"]:
            reasons_b.append("pre_pet_not_quantitative")
        if row["pre_pet_converted"] and require_pre_ct and not row["pre_has_ct"]:
            reasons_b.append("pre_no_ct")
        if row["pre_pet_assigned"] and not math.isfinite(row["pre_day"]):
            reasons_b.append("pre_day_unknown")
        if not (math.isfinite(row["os_days"]) and math.isfinite(row["os_event"])):
            reasons_b.append("os_unknown")
        row["baseline_eligible"] = not reasons_b

        # ---------------------------------------------------------- landmark
        reasons_l: list[str] = []
        L = row["post_day"]
        if not row["post_pet_assigned"]:
            reasons_l.append("no_post_pet")
        elif not row["post_pet_converted"]:
            n = nif.get((pid, "post"))
            reasons_l.append("post_pet_not_quantitative" if n is not None else "post_pet_not_converted")
        elif not row["post_pet_quantitative"]:
            reasons_l.append("post_pet_not_quantitative")
        if row["post_pet_converted"] and require_post_ct and not row["post_has_ct"]:
            reasons_l.append("post_no_ct")
        if row["post_pet_assigned"]:
            if not math.isfinite(L):
                reasons_l.append("post_day_unknown")
            elif math.isfinite(row["pre_day"]) and L <= row["pre_day"]:
                reasons_l.append("post_not_after_pre")
            elif math.isfinite(row["os_days"]) and row["os_days"] < L:
                reasons_l.append("died_before_landmark" if row["os_event"] == 1 else "censored_before_landmark")
        row["landmark_eligible"] = row["baseline_eligible"] and not reasons_l

        # ---------------------------------------------------------- primary
        reasons_p: list[str] = []
        if not row["pre_crops"]:
            reasons_p.append("pre_crops_missing")
        if not row["post_crops"]:
            reasons_p.append("post_crops_missing")
        present = [s for s in CLINICAL_SLOTS if s in c.index]
        if len(present) < len(CLINICAL_SLOTS) or row["partition"] not in PARTITIONS:
            reasons_p.append("clinical_slots_missing")
        if not row["endpoint_resolved"]:
            reasons_p.append("endpoint_unresolved")
        row["primary_cohort"] = row["landmark_eligible"] and not reasons_p

        row["baseline_exclusion"] = ";".join(reasons_b) or None
        row["landmark_exclusion"] = ";".join(reasons_l) if row["baseline_eligible"] and reasons_l else None
        row["primary_exclusion"] = ";".join(reasons_p) if row["landmark_eligible"] and reasons_p else None
        if not row["baseline_eligible"]:
            row["exclusion_stage"], row["exclusion_reason"] = "baseline", reasons_b[0]
        elif not row["landmark_eligible"]:
            row["exclusion_stage"], row["exclusion_reason"] = "landmark", reasons_l[0]
        elif not row["primary_cohort"]:
            row["exclusion_stage"], row["exclusion_reason"] = "primary", reasons_p[0]
        else:
            row["exclusion_stage"], row["exclusion_reason"] = None, None

        # ---------------------------------------------------------- landmark quantities
        row["landmark_day"] = L if row["landmark_eligible"] else float("nan")
        row["interval_days"] = (L - row["pre_day"]) if math.isfinite(L) and math.isfinite(row["pre_day"]) \
            else float("nan")
        if row["landmark_eligible"]:
            row["residual_time_days"] = row["os_days"] - L
            row["residual_event"] = float(row["os_event"])
        else:
            row["residual_time_days"] = float("nan")
            row["residual_event"] = float("nan")

        # ---------------------------------------------------------- clinical slots
        for s in CLINICAL_SLOTS:
            val = c.get(s)
            row[s] = float(val) if _finite(val) else float("nan")
            miss = c.get(f"{s}_missing")
            row[f"{s}_missing"] = int(miss) if _finite(miss) else int(not _finite(val))
        row["scan_interval_source"] = "clinical" if _finite(row["scan_interval_days"]) else None
        if not _finite(row["scan_interval_days"]) and row["landmark_eligible"] and row["interval_days"] > 0:
            row["scan_interval_days"] = row["interval_days"]
            row["scan_interval_days_missing"] = 0
            row["scan_interval_source"] = "imaging_days"
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("patient_id", kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------- summaries
def _quantiles(x: pd.Series) -> dict[str, float]:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    if x.size == 0:
        return {}
    return {"median": float(np.median(x)), "iqr_lo": float(np.percentile(x, 25)),
            "iqr_hi": float(np.percentile(x, 75)), "min": float(x.min()), "max": float(x.max()),
            "n": int(x.size)}


def flow_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Cohort flow counts overall and per partition, interval summaries and exclusion counts."""
    out: dict[str, Any] = {"n_registered": int(len(df))}
    groups = {"combined": df, **{PARTITION_KEYS[p]: df[df["partition"] == p] for p in PARTITIONS}}
    for name, g in groups.items():
        primary = g[g["primary_cohort"]]
        out[name] = {
            "n_registered": int(len(g)),
            "n_baseline": int(g["baseline_eligible"].sum()),
            "n_landmark": int(g["landmark_eligible"].sum()),
            "n_primary": int(g["primary_cohort"].sum()),
            "n_primary_events": int(primary["residual_event"].fillna(0).sum()),
            "n_primary_post_ct": int(primary["post_has_ct"].sum()),
            "interval": _quantiles(primary.loc[primary["interval_days"] > 0, "interval_days"]),
            "residual_time": _quantiles(primary["residual_time_days"]),
        }
    exc: dict[str, dict[str, int]] = {s: {} for s in STAGES}
    for (stage, reason), n in Counter(zip(df["exclusion_stage"], df["exclusion_reason"])).items():
        if stage is not None and isinstance(stage, str):
            exc[stage][str(reason)] = int(n)
    out["exclusion"] = exc
    all_reasons: dict[str, dict[str, int]] = {}
    for stage, col in (("baseline", "baseline_exclusion"), ("landmark", "landmark_exclusion"),
                       ("primary", "primary_exclusion")):
        cnt: Counter[str] = Counter()
        for v in df[col].dropna():
            cnt.update(str(v).split(";"))
        all_reasons[stage] = dict(cnt)
    out["criteria_failed"] = all_reasons
    out["day_sources"] = {v: {k: int(n) for k, n in df.loc[df["landmark_eligible"], f"{v}_day_source"]
                              .value_counts().items()} for v in VISITS}
    return out


# --------------------------------------------------------------------------- run
def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def run(paths: Paths, require_pre_ct: bool = True, require_post_ct: bool = True) -> dict[str, Any]:
    """Assemble and write the cohort table and the flow summary."""
    status = StatusWriter("cohort", total=1, directory=paths.status)
    try:
        clinical = _read(paths.derived / "clinical.parquet")
        endpoints = _read(paths.derived / "endpoints.parquet", required=False)
        visits = _read(paths.derived / "visits.parquet", required=False)
        nifti = _read(paths.derived / "nifti_index.parquet", required=False)
        assert clinical is not None
        df = assemble_cohort(clinical, endpoints, visits, nifti, crop_status(paths),
                             require_pre_ct=require_pre_ct, require_post_ct=require_post_ct)
        _write_parquet_atomic(df, paths.derived / "cohort.parquet")
        summary = flow_summary(df)
        summary["criteria"] = {"require_pre_ct": require_pre_ct, "require_post_ct": require_post_ct,
                               "day_agreement_days": DAY_AGREEMENT_DAYS}
        summary["created"] = time.time()
        flow_path = paths.derived / "cohort_flow.json"
        tmp = flow_path.with_name(f".{flow_path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(summary, f, indent=1)
        os.replace(tmp, flow_path)
        c = summary["combined"]
        status.step(message=f"baseline {c['n_baseline']}, landmark {c['n_landmark']}, primary {c['n_primary']}",
                    combined={k: c[k] for k in ("n_baseline", "n_landmark", "n_primary")},
                    sample={k: summary["sample"][k] for k in ("n_baseline", "n_landmark", "n_primary")},
                    hb={k: summary["hb"][k] for k in ("n_baseline", "n_landmark", "n_primary")})
        status.finish()
        log.info("cohort: %d registered, %d baseline, %d landmark, %d primary", summary["n_registered"],
                 c["n_baseline"], c["n_landmark"], c["n_primary"])
        return summary
    except BaseException as exc:
        status.fail(f"cohort assembly failed: {exc!r}")
        raise


def build_parser() -> argparse.ArgumentParser:
    """Command-line parser of the cohort assembly."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-pre-ct", action="store_true",
                    help="do not require pretreatment CT for baseline eligibility")
    post = ap.add_mutually_exclusive_group()
    post.add_argument("--require-post-ct", dest="require_post_ct", action="store_true", default=True,
                      help="require post-treatment CT for landmark eligibility (default)")
    post.add_argument("--no-post-ct", dest="require_post_ct", action="store_false",
                      help="do not require post-treatment CT for landmark eligibility")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run(get_paths(), require_pre_ct=not args.no_pre_ct, require_post_ct=args.require_post_ct)
    print(json.dumps({k: v for k, v in summary.items() if k != "created"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
