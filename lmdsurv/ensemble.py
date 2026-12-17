"""Combine out-of-sample LMD-Surv member predictions for a common target fold."""
from __future__ import annotations

import argparse
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .survival.splits import HONEST_BROKER, normalize_partition

HB_FOLD = -1
HORIZON_1Y = 365.25
_SURV_RE = re.compile(r"^surv_(\d+(?:\.\d+)?)$")


def rank_normalise(x: Sequence[float] | np.ndarray) -> np.ndarray:
    """``(rank - 1) / (n - 1)`` in ``[0, 1]`` with average ranks for ties (0.5 for one value)."""
    v = np.asarray(x, dtype=float).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError("risk scores must be finite for rank normalisation")
    if v.size == 0:
        return v
    if v.size == 1:
        return np.full(1, 0.5)
    return (rankdata(v, method="average") - 1.0) / (v.size - 1.0)


def surv_columns(df: pd.DataFrame) -> list[tuple[str, float]]:
    """``(column, day)`` of every ``surv_<day>`` column, sorted by day."""
    out = [(str(c), float(m.group(1))) for c in df.columns if (m := _SURV_RE.match(str(c)))]
    return sorted(out, key=lambda x: x[1])


def survival_at(df: pd.DataFrame, times: Sequence[float]) -> np.ndarray:
    """Right-continuous step interpolation of the ``surv_<day>`` columns at ``times`` [n, len(times)]."""
    cols = surv_columns(df)
    if not cols:
        raise ValueError("prediction table has no surv_<day> columns")
    grid = np.array([t for _, t in cols])
    vals = df[[c for c, _ in cols]].to_numpy(dtype=float)
    idx = np.searchsorted(grid, np.asarray(times, dtype=float), side="right") - 1
    padded = np.concatenate([np.ones((vals.shape[0], 1)), vals], axis=1)
    return padded[:, idx + 1]


def _validate_member(table: pd.DataFrame, i: int, strict: bool) -> pd.DataFrame:
    """Check a single member without logging participant identifiers."""
    prefix = f"member {i}: "
    if table.empty or not table.columns.is_unique:
        raise ValueError(prefix + "empty table or duplicated column names")
    required = {"patient_id", "time", "event", "risk"}
    if strict:
        required.update({"partition", "fold", "entry"})
    if missing := required.difference(table.columns):
        raise ValueError(prefix + f"missing columns: {', '.join(sorted(missing))}")
    ids = table["patient_id"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise ValueError(prefix + "missing patient_id")
    if ids.astype(str).duplicated().any():
        raise ValueError(prefix + "duplicated patient_id")
    frame = table.assign(patient_id=ids.astype(str)).set_index("patient_id").sort_index()

    grid = surv_columns(frame)
    days = np.asarray([t for _, t in grid])
    if not grid or len(grid) != sum(str(c).startswith("surv_") for c in frame):
        raise ValueError(prefix + "missing or invalid surv_<day> columns")
    if not np.isfinite(days).all() or (np.diff(days) <= 0).any():
        raise ValueError(prefix + "grid days must be finite and unique")
    if strict and not days[0] <= HORIZON_1Y <= days[-1]:
        raise ValueError(prefix + "grid must cover day 365.25 for the one-year mortality estimate")
    columns = [c for c, _ in grid]
    numeric = [c for c in ("time", "event", "risk", "entry", "dt", "fold") if c in frame]
    try:
        values = frame[numeric + columns].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(prefix + "invalid numeric data") from exc
    if not np.isfinite(values).all():
        raise ValueError(prefix + "outcomes, risk and survival predictions must be finite")
    if (values[:, 0] < 0).any() or not np.isin(values[:, 1], [0, 1]).all():
        raise ValueError(prefix + "time must be nonnegative and event must be binary")
    curves = values[:, len(numeric):]
    if (curves < 0).any() or (curves > 1).any() or (np.diff(curves, axis=1) > 1e-7).any():
        raise ValueError(prefix + "survival curves must be non-increasing probabilities in [0, 1]")

    if strict:
        if "n_members" in frame:
            raise ValueError(prefix + "use individual predictions, not an existing ensemble")
        partitions = frame["partition"].map(normalize_partition)
        folds = frame["fold"].astype(float)
        if partitions.nunique() != 1 or folds.nunique() != 1:
            raise ValueError(prefix + "expected one partition and fold")
        hb = partitions.iloc[0] == HONEST_BROKER
        fold = folds.iloc[0]
        if not fold.is_integer() or (fold != HB_FOLD if hb else fold < 0):
            raise ValueError(prefix + "fold does not match the partition")
        if "role" in frame and not frame["role"].fillna("").eq("hb" if hb else "test").all():
            raise ValueError(prefix + "expected held-out predictions for this partition")
        frame["partition"] = partitions
        frame["fold"] = int(fold)
    return frame


def combine_predictions(tables: Sequence[pd.DataFrame], *, strict: bool = False) -> pd.DataFrame:
    """Average member prediction tables of the same patients.

    Returns one row per patient (sorted by ``patient_id``) with ``patient_id, partition, fold,
    time, event, entry[, dt], risk, risk_mean_1y, risk_member_sd, n_members`` and the shared
    ``surv_<t>`` columns.

    The CLI uses strict mode, requiring the same test fold, grid and observation
    metadata. The original library mode accepts shared grid columns and optional
    partition, fold and entry fields.

    Raises:
        ValueError: when the members cover different patients, disagree on partitions or outcomes,
            or share no survival grid time.
    """
    if not tables:
        raise ValueError("no member prediction tables")
    frames = [_validate_member(t, i, strict) for i, t in enumerate(tables)]
    ids = frames[0].index
    for i, f in enumerate(frames[1:], start=1):
        if not f.index.equals(ids):
            raise ValueError(f"member {i} predicts different patients")
        if strict and surv_columns(f) != surv_columns(frames[0]):
            raise ValueError(f"member {i} disagrees on the survival grid")
        for col in ("time", "event", "entry", "dt", "fold"):
            if (col in f) != (col in frames[0]):
                raise ValueError(f"member {i} disagrees on the presence of {col!r}")
            if col in f and not np.array_equal(f[col].to_numpy(float), frames[0][col].to_numpy(float)):
                raise ValueError(f"member {i} disagrees on {col!r}")
        if ("partition" in f.columns) != ("partition" in frames[0].columns):
            raise ValueError("all prediction tables must use the same partition schema")
        if "partition" in f.columns and not (
                f["partition"].map(normalize_partition) == frames[0]["partition"].map(normalize_partition)).all():
            raise ValueError(f"member {i} disagrees on the partition")
    days = None
    for f in frames:
        d = {c: t for c, t in surv_columns(f)}
        days = d if days is None else {c: t for c, t in days.items() if c in d}
    if not days:
        raise ValueError("members share no surv_<day> grid column")
    cols = [c for c, _ in sorted(days.items(), key=lambda kv: kv[1])]
    surv = np.mean([f[cols].to_numpy(float) for f in frames], axis=0)
    u = np.stack([rank_normalise(f["risk"].to_numpy(float)) for f in frames])
    mort_1y = np.mean([1.0 - survival_at(f.reset_index(), [HORIZON_1Y])[:, 0] for f in frames], axis=0)
    base = frames[0]
    out = pd.DataFrame({
        "patient_id": ids.to_numpy(),
        "partition": base["partition"].to_numpy() if "partition" in base.columns else None,
        "fold": base["fold"].to_numpy() if "fold" in base.columns else HB_FOLD,
        "time": base["time"].to_numpy(float),
        "event": base["event"].to_numpy(float).astype(int),
        "entry": base["entry"].to_numpy(float) if "entry" in base.columns else np.nan,
    })
    if all("dt" in f.columns for f in frames):
        out["dt"] = base["dt"].to_numpy(float)
    out["risk"] = u.mean(axis=0)
    out["risk_mean_1y"] = mort_1y
    out["risk_member_sd"] = u.std(axis=0, ddof=1) if len(frames) > 1 else 0.0
    out["n_members"] = len(frames)
    surv_df = pd.DataFrame(np.clip(surv, 0.0, 1.0), columns=cols)
    return pd.concat([out.reset_index(drop=True), surv_df], axis=1)


def ensemble_files(files: Sequence[Path], output: Path) -> pd.DataFrame:
    """Combine distinct local member files and publish a new Parquet file."""
    if os.path.lexists(output):
        raise FileExistsError("Choose a new output file. Existing files are never overwritten.")
    tables = []
    seen = set()
    for i, path in enumerate(files):
        if not path.is_file():
            raise ValueError(f"member {i}: expected a local Parquet file")
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key in seen:
            raise ValueError(f"member {i}: repeated input file")
        seen.add(key)
        with path.open("rb") as stream:
            tables.append(pd.read_parquet(stream, engine="pyarrow"))
    result = combine_predictions(tables, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Link a completed file into place atomically, including on concurrent runs.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ensemble-") as folder:
        temporary = Path(folder) / "output.parquet"
        result.to_parquet(temporary, index=False, engine="pyarrow")
        os.link(temporary, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New Parquet file for one test fold.")
    parser.add_argument("members", nargs="+", type=Path, help="One predictions.parquet per trained member.")
    args = parser.parse_args()
    try:
        result = ensemble_files(args.members, args.output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"Cannot read or write local Parquet files ({type(exc).__name__}).")
    print(f"Combined {len(args.members)} members for {len(result)} patients.")


if __name__ == "__main__":
    main()
