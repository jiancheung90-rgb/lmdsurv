"""Patient partitions and nested, event-stratified cross-validation folds.

The honest-broker partition is fixed and never enters a development fold. The
development partition is split into ``n_outer`` event-stratified outer folds; within
each outer-training set, ``n_inner`` event-stratified inner folds are used for
hyperparameter selection and early stopping. An additional set of inner folds over the
complete development partition (key ``"final"``) supports the final model that is
trained on all development data and evaluated once on the honest-broker partition.

Fold assignment is deterministic given the cohort table (``patient_id``, ``event``,
partition) and the seed, and is persisted to ``<derived>/splits.json``.

CLI::

    python -m lmdsurv.survival.splits --cohort workspace/data/derived/cohort.parquet --filter-column primary_cohort --event-column residual_event
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import DEFAULT_SEED, N_INNER_FOLDS, N_OUTER_FOLDS, get_paths
from ..status import StatusWriter

logger = logging.getLogger("lmdsurv.survival.splits")

DEVELOPMENT = "development"
HONEST_BROKER = "honest_broker"
FINAL = "final"
SPLITS_VERSION = 1

_PARTITION_ALIASES = {
    "development": DEVELOPMENT,
    "dev": DEVELOPMENT,
    "sample": DEVELOPMENT,
    "set1": DEVELOPMENT,
    "honest_broker": HONEST_BROKER,
    "honest-broker": HONEST_BROKER,
    "honestbroker": HONEST_BROKER,
    "hb": HONEST_BROKER,
    "set2": HONEST_BROKER,
}

__all__ = [
    "DEVELOPMENT",
    "HONEST_BROKER",
    "FINAL",
    "SplitsMismatchError",
    "Splits",
    "normalize_partition",
    "stratified_assignment",
    "make_splits",
    "load_splits",
    "make_or_load_splits",
    "default_splits_path",
]


class SplitsMismatchError(RuntimeError):
    """Raised when a persisted split file does not match the requested cohort/settings."""


def default_splits_path() -> Path:
    """Default location of the persisted folds."""
    return get_paths().derived / "splits.json"


def normalize_partition(value: Any) -> str:
    """Map partition labels (and boolean honest-broker flags) to canonical names."""
    if isinstance(value, (bool, np.bool_)):
        return HONEST_BROKER if value else DEVELOPMENT
    key = str(value).strip().lower()
    if key not in _PARTITION_ALIASES:
        raise ValueError(f"unknown partition label {value!r}")
    return _PARTITION_ALIASES[key]


def _cohort_frame(cohort: pd.DataFrame) -> pd.DataFrame:
    """Validate and canonicalise a cohort table to ``patient_id, event, partition``."""
    if "patient_id" not in cohort.columns or "event" not in cohort.columns:
        raise ValueError("cohort table needs columns 'patient_id' and 'event'")
    if "partition" in cohort.columns:
        part = cohort["partition"].map(normalize_partition)
    elif "honest_broker" in cohort.columns:
        part = cohort["honest_broker"].astype(bool).map(normalize_partition)
    else:
        raise ValueError("cohort table needs a 'partition' or boolean 'honest_broker' column")
    df = pd.DataFrame({
        "patient_id": cohort["patient_id"].astype(str).to_numpy(),
        "event": cohort["event"].astype(float).astype(int).to_numpy(),
        "partition": part.to_numpy(),
    })
    if df["patient_id"].duplicated().any():
        dup = df.loc[df["patient_id"].duplicated(), "patient_id"].tolist()[:5]
        raise ValueError(f"duplicated patient identifiers in cohort table: {dup}")
    if not df["event"].isin([0, 1]).all():
        raise ValueError("event must be 0/1")
    return df.sort_values("patient_id", kind="mergesort").reset_index(drop=True)


def _cohort_hash(df: pd.DataFrame) -> str:
    payload = "\n".join(f"{p}\t{e}\t{q}" for p, e, q in df[["patient_id", "event", "partition"]].itertuples(index=False))
    return hashlib.sha256(payload.encode()).hexdigest()


def _derive_seed(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def stratified_assignment(
    ids: Sequence[str], strata: Sequence[int], n_folds: int, rng: np.random.Generator
) -> dict[str, int]:
    """Deterministically assign ids to ``n_folds`` folds, balancing each stratum.

    Within every stratum (processed in sorted order) ids are shuffled and dealt
    round-robin; the dealing position carries over between strata so fold sizes differ
    by at most one.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    ids_arr = np.asarray(ids, dtype=object)
    st = np.asarray(strata)
    if ids_arr.size < n_folds:
        raise ValueError(f"cannot split {ids_arr.size} patients into {n_folds} folds")
    out: dict[str, int] = {}
    offset = 0
    for s in sorted(np.unique(st).tolist()):
        members = np.sort(ids_arr[st == s].astype(str))
        perm = rng.permutation(members.size)
        for rank, j in enumerate(perm):
            out[str(members[j])] = int((offset + rank) % n_folds)
        offset = (offset + members.size) % n_folds
    return out


@dataclass
class Splits:
    """Persisted partition and nested fold assignment.

    Attributes:
        outer: development patient -> outer fold.
        inner: outer fold key (``"0"`` .. ``"K-1"`` and ``"final"``) -> patient -> inner fold.
    """

    seed: int
    n_outer: int
    n_inner: int
    cohort_hash: str
    development: list[str]
    honest_broker: list[str]
    outer: dict[str, int]
    inner: dict[str, dict[str, int]]
    events: dict[str, int] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    version: int = SPLITS_VERSION

    # ------------------------------------------------------------------ id helpers
    def outer_test_ids(self, k: int) -> list[str]:
        """Development patients held out in outer fold ``k``."""
        return sorted(p for p, f in self.outer.items() if f == k)

    def outer_train_ids(self, k: int) -> list[str]:
        """Development patients used for training in outer fold ``k``."""
        return sorted(p for p, f in self.outer.items() if f != k)

    def inner_ids(self, k: int | str, j: int) -> tuple[list[str], list[str]]:
        """``(train_ids, val_ids)`` of inner fold ``j`` within outer fold ``k`` (or ``"final"``)."""
        assign = self.inner[str(k)]
        return (sorted(p for p, f in assign.items() if f != j),
                sorted(p for p, f in assign.items() if f == j))

    def iter_outer(self) -> Iterator[tuple[int, list[str], list[str]]]:
        """Yield ``(k, train_ids, test_ids)`` for every outer fold."""
        for k in range(self.n_outer):
            yield k, self.outer_train_ids(k), self.outer_test_ids(k)

    def iter_inner(self, k: int | str) -> Iterator[tuple[int, list[str], list[str]]]:
        """Yield ``(j, train_ids, val_ids)`` for the inner folds of outer fold ``k``."""
        for j in range(self.n_inner):
            tr, va = self.inner_ids(k, j)
            yield j, tr, va

    def triplet_ids(self, k: int | str, j: int) -> tuple[list[str], list[str], list[str]]:
        """``(train, val, test)`` ids: inner fold ``j`` of outer fold ``k`` as validation and
        the outer fold as test; for ``k == "final"`` the test set is the honest-broker
        partition."""
        tr, va = self.inner_ids(k, j)
        te = list(self.honest_broker) if str(k) == FINAL else self.outer_test_ids(int(k))
        return tr, va, te

    # -------------------------------------------------------------- index helpers
    @staticmethod
    def _positions(patient_ids: Sequence[str]) -> dict[str, int]:
        pos: dict[str, int] = {}
        for i, p in enumerate(patient_ids):
            pos.setdefault(str(p), i)
        return pos

    def triplet_indices(
        self, patient_ids: Sequence[str], k: int | str, j: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row indices into ``patient_ids`` for :meth:`triplet_ids`.

        Patients absent from ``patient_ids`` are skipped (e.g. a table restricted to a
        modelling cohort).
        """
        pos = self._positions(patient_ids)
        return tuple(  # type: ignore[return-value]
            np.asarray([pos[p] for p in ids if p in pos], dtype=np.int64)
            for ids in self.triplet_ids(k, j)
        )

    def iter_triplet_indices(
        self, patient_ids: Sequence[str], inner_fold: int | None = 0
    ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(k, j, train_idx, val_idx, test_idx)`` over the outer folds.

        Args:
            patient_ids: row order of the table the indices refer to.
            inner_fold: the inner fold used as validation set for each outer fold;
                ``None`` iterates over all inner folds.
        """
        js = range(self.n_inner) if inner_fold is None else [inner_fold]
        for k in range(self.n_outer):
            for j in js:
                tr, va, te = self.triplet_indices(patient_ids, k, j)
                yield k, j, tr, va, te

    def partition_of(self, patient_id: str) -> str | None:
        """Partition of a patient, or ``None`` if the patient is not in the cohort."""
        if patient_id in self.outer:
            return DEVELOPMENT
        if patient_id in set(self.honest_broker):
            return HONEST_BROKER
        return None

    # -------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "seed": self.seed,
            "n_outer": self.n_outer,
            "n_inner": self.n_inner,
            "cohort_hash": self.cohort_hash,
            "created": self.created,
            "development": self.development,
            "honest_broker": self.honest_broker,
            "events": self.events,
            "outer": self.outer,
            "inner": self.inner,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Splits":
        return cls(
            seed=int(d["seed"]),
            n_outer=int(d["n_outer"]),
            n_inner=int(d["n_inner"]),
            cohort_hash=str(d["cohort_hash"]),
            development=list(d["development"]),
            honest_broker=list(d["honest_broker"]),
            outer={str(k): int(v) for k, v in d["outer"].items()},
            inner={str(k): {str(p): int(f) for p, f in v.items()} for k, v in d["inner"].items()},
            events={str(k): int(v) for k, v in d.get("events", {}).items()},
            created=float(d.get("created", 0.0)),
            version=int(d.get("version", SPLITS_VERSION)),
        )

    def save(self, path: Path) -> None:
        """Atomically write the split file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=1, sort_keys=False)
        os.replace(tmp, path)

    def summary(self) -> dict[str, Any]:
        """Fold sizes and event counts per outer fold."""
        rows = []
        for k in range(self.n_outer):
            ids = self.outer_test_ids(k)
            rows.append({"fold": k, "n": len(ids), "events": int(sum(self.events.get(p, 0) for p in ids))})
        return {
            "n_development": len(self.development),
            "n_honest_broker": len(self.honest_broker),
            "events_development": int(sum(self.events.get(p, 0) for p in self.development)),
            "events_honest_broker": int(sum(self.events.get(p, 0) for p in self.honest_broker)),
            "outer_folds": rows,
        }


def make_splits(
    cohort: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
) -> Splits:
    """Build the nested event-stratified fold assignment for a cohort table.

    Args:
        cohort: table with ``patient_id``, ``event`` and either ``partition``
            (``development``/``sample`` or ``honest_broker``) or a boolean
            ``honest_broker`` column.
        seed: master seed; each fold level uses an independent derived stream.
        n_outer, n_inner: numbers of outer and inner folds.
    """
    df = _cohort_frame(cohort)
    dev = df[df["partition"] == DEVELOPMENT]
    hb = df[df["partition"] == HONEST_BROKER]
    dev_ids = dev["patient_id"].tolist()
    dev_events = dict(zip(dev["patient_id"], dev["event"]))
    outer = stratified_assignment(dev_ids, dev["event"].tolist(), n_outer, _derive_seed(seed, 0))
    inner: dict[str, dict[str, int]] = {}
    for k in range(n_outer):
        train = [p for p in dev_ids if outer[p] != k]
        inner[str(k)] = stratified_assignment(
            train, [dev_events[p] for p in train], n_inner, _derive_seed(seed, 1, k))
    inner[FINAL] = stratified_assignment(
        dev_ids, [dev_events[p] for p in dev_ids], n_inner, _derive_seed(seed, 2))
    events = {str(p): int(e) for p, e in zip(df["patient_id"], df["event"])}
    return Splits(
        seed=int(seed),
        n_outer=int(n_outer),
        n_inner=int(n_inner),
        cohort_hash=_cohort_hash(df),
        development=dev_ids,
        honest_broker=hb["patient_id"].tolist(),
        outer=outer,
        inner=inner,
        events=events,
    )


def load_splits(path: Path | None = None) -> Splits:
    """Load a persisted split file."""
    path = path or default_splits_path()
    with open(path) as f:
        return Splits.from_dict(json.load(f))


def make_or_load_splits(
    cohort: pd.DataFrame,
    path: Path | None = None,
    seed: int = DEFAULT_SEED,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
    force: bool = False,
) -> Splits:
    """Return persisted splits if they match the cohort and settings, else create them.

    An existing file that does not match raises :class:`SplitsMismatchError` unless
    ``force`` is set, in which case the old file is kept as a timestamped backup and the
    splits are regenerated.
    """
    path = path or default_splits_path()
    df = _cohort_frame(cohort)
    wanted = (_cohort_hash(df), int(seed), int(n_outer), int(n_inner))
    if path.exists():
        existing = load_splits(path)
        have = (existing.cohort_hash, existing.seed, existing.n_outer, existing.n_inner)
        if have == wanted:
            logger.info("reusing splits at %s", path)
            return existing
        if not force:
            raise SplitsMismatchError(
                f"{path} was built for a different cohort or settings "
                f"(seed/outer/inner {have[1:]} vs {wanted[1:]}, cohort hash match: {have[0] == wanted[0]}); "
                "pass force=True (--force) to regenerate")
        backup = path.with_name(f"{path.stem}.{int(time.time())}.bak{path.suffix}")
        shutil.copy2(path, backup)
        logger.warning("regenerating splits; previous file kept at %s", backup)
    splits = make_splits(df, seed=seed, n_outer=n_outer, n_inner=n_inner)
    splits.save(path)
    logger.info("wrote splits to %s", path)
    return splits


# --------------------------------------------------------------------------- CLI
def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"unsupported table format: {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or verify nested event-stratified folds.")
    parser.add_argument("--cohort", type=Path, required=True,
                        help="cohort table (parquet/csv) with patient_id, event and partition columns")
    parser.add_argument("--filter-column", default=None,
                        help="optional boolean column; only rows where it is true are split")
    parser.add_argument("--event-column", default="event", help="column holding the event indicator")
    parser.add_argument("--out", type=Path, default=None, help="output path (default <derived>/splits.json)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-outer", type=int, default=N_OUTER_FOLDS)
    parser.add_argument("--n-inner", type=int, default=N_INNER_FOLDS)
    parser.add_argument("--force", action="store_true", help="regenerate even if a different split file exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    status = StatusWriter("splits", total=1)
    try:
        table = _read_table(args.cohort)
        if args.filter_column:
            table = table[table[args.filter_column].astype(bool)]
        if args.event_column != "event":
            table = table.rename(columns={args.event_column: "event"})
        splits = make_or_load_splits(table, path=args.out, seed=args.seed, n_outer=args.n_outer,
                                     n_inner=args.n_inner, force=args.force)
    except Exception as exc:  # record the error before re-raising
        status.fail(f"{type(exc).__name__}: {exc}")
        raise
    summary = splits.summary()
    status.step(message=f"{summary['n_development']} development / {summary['n_honest_broker']} honest-broker",
                **{k: v for k, v in summary.items() if k != "outer_folds"})
    status.finish()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
