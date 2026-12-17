"""Patient-level non-parametric bootstrap for performance metrics.

Completed prediction tables are resampled at the patient level with replacement and
any metric callable is re-evaluated on each replicate. Resampling indices are drawn in
the parent process from one seeded generator, so results are identical for any number of
workers. Intervals are percentile intervals and are conditional on the fitted models.

Example::

    from functools import partial
    from lmdsurv.survival.metrics import CensoringKM, uno_cindex

    cens = CensoringKM(train_time, train_event)
    res = bootstrap_metric(
        lambda time, event, risk: uno_cindex(time, event, risk, censoring=cens),
        {"time": t, "event": e, "risk": r},
        n_boot=1000, seed=2024,
    )
    res.estimate, res.ci_low, res.ci_high
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..config import DEFAULT_SEED

logger = logging.getLogger("lmdsurv.survival.bootstrap")

__all__ = [
    "BootstrapResult",
    "PairedBootstrapResult",
    "bootstrap_indices",
    "bootstrap_metric",
    "paired_bootstrap",
    "align_prediction_tables",
]

Data = Union[Mapping[str, Any], pd.DataFrame]
MetricFn = Callable[..., float]

DEFAULT_N_BOOT = 1000


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate with a percentile bootstrap interval."""

    estimate: float
    ci_low: float
    ci_high: float
    se: float
    n_boot: int
    n_valid: int
    level: float
    replicates: np.ndarray

    def as_dict(self, include_replicates: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if include_replicates:
            d["replicates"] = self.replicates.tolist()
        else:
            d.pop("replicates")
        return d


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired comparison ``metric(a) - metric(b)`` on shared resamples."""

    estimate_a: float
    estimate_b: float
    difference: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot: int
    n_valid: int
    level: float
    replicates: np.ndarray

    def as_dict(self, include_replicates: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if include_replicates:
            d["replicates"] = self.replicates.tolist()
        else:
            d.pop("replicates")
        return d


# --------------------------------------------------------------------------- data access
def _n_rows(data: Data) -> int:
    if isinstance(data, pd.DataFrame):
        return len(data)
    lengths = {len(np.asarray(v)) for v in data.values() if np.ndim(v) > 0}
    if len(lengths) != 1:
        raise ValueError(f"all arrays in the data mapping must share their first dimension, got {lengths}")
    return lengths.pop()


def _take(data: Data, idx: np.ndarray) -> Data:
    if isinstance(data, pd.DataFrame):
        return data.iloc[idx].reset_index(drop=True)
    return {k: (np.asarray(v)[idx] if np.ndim(v) > 0 else v) for k, v in data.items()}


def _call(metric: MetricFn, data: Data) -> float:
    if isinstance(data, pd.DataFrame):
        return float(metric(data))
    return float(metric(**data))


def _safe_call(metric: MetricFn, data: Data) -> float:
    try:
        v = _call(metric, data)
    except (ValueError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError) as exc:
        logger.debug("bootstrap replicate failed: %s", exc)
        return float("nan")
    return v if math.isfinite(v) else float("nan")


# --------------------------------------------------------------------------- resampling
def bootstrap_indices(
    n: int,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    clusters: Sequence[Any] | None = None,
    strata: Sequence[Any] | None = None,
) -> list[np.ndarray]:
    """Row indices of each bootstrap replicate.

    Args:
        n: number of rows.
        clusters: optional patient identifier per row; whole patients are resampled and
            all of their rows are kept together. Defaults to one row per patient.
        strata: optional stratum per row (constant within a patient); patients are
            resampled within each stratum, preserving stratum sizes.
    """
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    if clusters is None:
        cl_codes = np.arange(n)
    else:
        cl_codes = pd.factorize(pd.Series(list(clusters)), sort=True)[0]
        if len(cl_codes) != n:
            raise ValueError("clusters must have one entry per row")
    n_cl = int(cl_codes.max()) + 1 if n else 0
    rows_of = [np.flatnonzero(cl_codes == c) for c in range(n_cl)] if clusters is not None else None
    if strata is None:
        groups = [np.arange(n_cl)]
    else:
        st = np.asarray(list(strata))
        if len(st) != n:
            raise ValueError("strata must have one entry per row")
        cl_stratum = np.empty(n_cl, dtype=object)
        for c in range(n_cl):
            vals = set(st[cl_codes == c].tolist())
            if len(vals) != 1:
                raise ValueError("strata must be constant within a cluster")
            cl_stratum[c] = vals.pop()
        keys = sorted(set(cl_stratum.tolist()), key=str)
        groups = [np.flatnonzero(cl_stratum == k) for k in keys]
    out: list[np.ndarray] = []
    for _ in range(n_boot):
        chosen = np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in groups if g.size])
        if rows_of is None:
            out.append(chosen.astype(np.int64))
        else:
            out.append(np.concatenate([rows_of[c] for c in chosen]).astype(np.int64))
    return out


def _run_replicates(metric: MetricFn, datasets: Sequence[Data], idx_batch: Sequence[np.ndarray]) -> np.ndarray:
    res = np.empty((len(idx_batch), len(datasets)), dtype=float)
    for b, idx in enumerate(idx_batch):
        for d, data in enumerate(datasets):
            res[b, d] = _safe_call(metric, _take(data, idx))
    return res


def _evaluate(
    metric: MetricFn, datasets: Sequence[Data], indices: list[np.ndarray], n_jobs: int
) -> np.ndarray:
    n_boot = len(indices)
    if n_jobs == 1 or n_boot < 2:
        return _run_replicates(metric, datasets, indices)
    n_workers = min(n_jobs if n_jobs > 0 else 8, n_boot)
    bounds = np.linspace(0, n_boot, n_workers + 1).astype(int)
    parts = Parallel(n_jobs=n_workers, backend="loky")(
        delayed(_run_replicates)(metric, datasets, indices[lo:hi])
        for lo, hi in zip(bounds[:-1], bounds[1:]) if hi > lo
    )
    return np.concatenate(parts, axis=0)


def _percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def _warn_failures(n_valid: int, n_boot: int) -> None:
    if n_valid < n_boot:
        logger.warning("%d of %d bootstrap replicates could not be evaluated and were excluded",
                       n_boot - n_valid, n_boot)


# --------------------------------------------------------------------------- public API
def bootstrap_metric(
    metric: MetricFn,
    data: Data,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    n_jobs: int = 8,
    clusters: Sequence[Any] | str | None = None,
    strata: Sequence[Any] | str | None = None,
) -> BootstrapResult:
    """Point estimate and percentile bootstrap interval of a metric.

    Args:
        metric: callable evaluated as ``metric(**data)`` for a mapping of arrays or
            ``metric(data)`` for a DataFrame. Fixed inputs (such as the training reference
            for IPCW) should be bound beforehand. Replicates raising ``ValueError`` or
            returning non-finite values are excluded from the interval.
        data: prediction table, resampled along its first dimension.
        n_boot: number of bootstrap replicates.
        seed: seed for the resampling indices.
        level: interval coverage.
        n_jobs: joblib workers (``1`` runs serially; ``-1`` uses 8 workers).
        clusters: patient identifier per row, or a column/key name of ``data``.
        strata: stratum per row, or a column/key name of ``data``.
    """
    n = _n_rows(data)
    clusters = _resolve_column(data, clusters)
    strata = _resolve_column(data, strata)
    estimate = _call(metric, data)
    indices = bootstrap_indices(n, n_boot=n_boot, seed=seed, clusters=clusters, strata=strata)
    reps = _evaluate(metric, [data], indices, n_jobs)[:, 0]
    n_valid = int(np.isfinite(reps).sum())
    _warn_failures(n_valid, n_boot)
    lo, hi = _percentile_ci(reps, level)
    se = float(np.nanstd(reps, ddof=1)) if n_valid > 1 else float("nan")
    return BootstrapResult(estimate=float(estimate), ci_low=lo, ci_high=hi, se=se, n_boot=n_boot,
                           n_valid=n_valid, level=level, replicates=reps)


def paired_bootstrap(
    metric: MetricFn,
    data_a: Data,
    data_b: Data,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    n_jobs: int = 8,
    clusters: Sequence[Any] | str | None = None,
    strata: Sequence[Any] | str | None = None,
) -> PairedBootstrapResult:
    """Paired bootstrap of ``metric(a) - metric(b)`` for two aligned prediction tables.

    Both tables must have identical row order (use :func:`align_prediction_tables`); every
    replicate applies the same resampled rows to both. The two-sided p-value is
    ``min(1, 2 * min(P(diff* <= 0), P(diff* >= 0)))`` over valid replicates.
    """
    n = _n_rows(data_a)
    if _n_rows(data_b) != n:
        raise ValueError("paired tables must have the same number of rows")
    clusters = _resolve_column(data_a, clusters)
    strata = _resolve_column(data_a, strata)
    est_a = _call(metric, data_a)
    est_b = _call(metric, data_b)
    indices = bootstrap_indices(n, n_boot=n_boot, seed=seed, clusters=clusters, strata=strata)
    both = _evaluate(metric, [data_a, data_b], indices, n_jobs)
    diff = both[:, 0] - both[:, 1]
    valid = np.isfinite(diff)
    n_valid = int(valid.sum())
    _warn_failures(n_valid, n_boot)
    lo, hi = _percentile_ci(diff, level)
    if n_valid:
        dv = diff[valid]
        p = float(min(1.0, 2.0 * min(np.mean(dv <= 0), np.mean(dv >= 0))))
    else:
        p = float("nan")
    return PairedBootstrapResult(
        estimate_a=float(est_a), estimate_b=float(est_b), difference=float(est_a - est_b),
        ci_low=lo, ci_high=hi, p_value=p, n_boot=n_boot, n_valid=n_valid, level=level, replicates=diff,
    )


def align_prediction_tables(
    a: pd.DataFrame,
    b: pd.DataFrame,
    on: str = "patient_id",
    check_columns: Sequence[str] = ("time", "event"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict two prediction tables to shared patients in identical order.

    Raises if outcome columns listed in ``check_columns`` disagree between the tables.
    """
    if a[on].duplicated().any() or b[on].duplicated().any():
        raise ValueError(f"'{on}' must be unique in both prediction tables")
    shared = sorted(set(a[on]).intersection(b[on]), key=str)
    if not shared:
        raise ValueError("prediction tables share no patients")
    dropped = len(a) + len(b) - 2 * len(shared)
    if dropped:
        logger.warning("aligning prediction tables drops %d unmatched rows", dropped)
    aa = a.set_index(on).loc[shared].reset_index()
    bb = b.set_index(on).loc[shared].reset_index()
    for c in check_columns:
        if c in aa.columns and c in bb.columns and not np.allclose(
                aa[c].to_numpy(dtype=float), bb[c].to_numpy(dtype=float)):
            raise ValueError(f"column '{c}' differs between the aligned prediction tables")
    return aa, bb


def _resolve_column(data: Data, spec: Sequence[Any] | str | None) -> Sequence[Any] | None:
    if spec is None or not isinstance(spec, str):
        return spec
    if isinstance(data, pd.DataFrame):
        return data[spec].tolist()
    return list(np.asarray(data[spec]))
