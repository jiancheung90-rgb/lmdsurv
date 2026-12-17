"""Discrimination, calibration and accuracy metrics for right-censored survival data.

All functions operate on plain numpy arrays:

* ``time``  -- observed follow-up (event or censoring time), shape ``(n,)``;
* ``event`` -- event indicator (``True``/``1`` = event), shape ``(n,)``;
* ``risk``  -- higher value means higher risk, shape ``(n,)`` or ``(n, n_times)``;
* ``surv``  -- predicted survival probabilities evaluated at ``times``, shape ``(n, n_times)``.

Metrics that use inverse probability of censoring weighting (IPCW) take a separate
*training reference* ``(train_time, train_event)`` from which the censoring survival
function is estimated with a reverse Kaplan--Meier estimator (:class:`CensoringKM`).
A fitted :class:`CensoringKM` can be passed through ``censoring=`` instead, which avoids
re-fitting inside bootstrap loops.

On untruncated data the estimators agree numerically with
``sksurv.metrics.concordance_index_ipcw``, ``cumulative_dynamic_auc``, ``brier_score``
and ``integrated_brier_score`` inside the time range where those are defined.
Delayed entry (left truncation) is supported by the concordance indices and the
censoring estimator through optional ``entry`` arrays.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

logger = logging.getLogger("lmdsurv.survival.metrics")

__all__ = [
    "KaplanMeier",
    "CensoringKM",
    "kaplan_meier",
    "ConcordanceResult",
    "concordance",
    "harrell_cindex",
    "uno_cindex",
    "cumulative_dynamic_auc",
    "brier_score",
    "integrated_brier_score",
    "CalibrationResult",
    "calibration_slope",
]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# Number of anchor rows processed at once by the pairwise concordance kernel.
_PAIR_BLOCK = 2048


# --------------------------------------------------------------------------- validation
def _as_time_event(time: ArrayLike, event: ArrayLike) -> tuple[FloatArray, BoolArray]:
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event).reshape(-1)
    if t.shape != e.shape:
        raise ValueError(f"time and event must have the same length, got {t.shape[0]} and {e.shape[0]}")
    if not np.all(np.isfinite(t)):
        raise ValueError("time contains non-finite values")
    if e.dtype != bool:
        if not np.all(np.isin(e, (0, 1))):
            raise ValueError("event must be boolean or contain only 0/1")
        e = e.astype(bool)
    return t, e


def _as_entry(entry: ArrayLike | None, n: int, time: FloatArray) -> FloatArray | None:
    if entry is None:
        return None
    a = np.asarray(entry, dtype=float).reshape(-1)
    if a.shape[0] != n:
        raise ValueError(f"entry must have length {n}, got {a.shape[0]}")
    if np.any(a > time):
        raise ValueError("entry times must not exceed observed exit times")
    return a


def _as_estimate(estimate: ArrayLike, n: int, n_times: int | None = None, name: str = "estimate") -> FloatArray:
    a = np.asarray(estimate, dtype=float)
    if a.shape[0] != n:
        raise ValueError(f"{name} must have {n} rows, got {a.shape[0]}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    if n_times is not None:
        if a.ndim == 1:
            a = np.broadcast_to(a[:, None], (n, n_times))
        elif a.ndim != 2 or a.shape[1] != n_times:
            raise ValueError(f"{name} must have shape ({n},) or ({n}, {n_times}), got {a.shape}")
    return a


def _as_times(times: ArrayLike) -> FloatArray:
    t = np.atleast_1d(np.asarray(times, dtype=float))
    if t.ndim != 1 or t.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    return t


# --------------------------------------------------------------------------- Kaplan-Meier
def _km_counts(
    time: FloatArray, event: BoolArray, entry: FloatArray | None
) -> tuple[FloatArray, NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Unique exit times with numbers of events, censorings and subjects at risk.

    A subject is at risk at ``u`` when ``entry < u <= time`` (``entry = -inf`` without
    delayed entry).
    """
    uniq, inverse = np.unique(time, return_inverse=True)
    n_events = np.bincount(inverse, weights=event.astype(float), minlength=uniq.size).astype(np.int64)
    n_total = np.bincount(inverse, minlength=uniq.size).astype(np.int64)
    n_cens = n_total - n_events
    exits_before = np.concatenate(([0], np.cumsum(n_total)[:-1]))
    if entry is None:
        n_risk = time.size - exits_before
    else:
        entered = np.searchsorted(np.sort(entry), uniq, side="left")  # entry < u
        n_risk = entered - exits_before
    return uniq, n_events, n_cens, n_risk.astype(np.int64)


@dataclass(frozen=True)
class KaplanMeier:
    """Right-continuous step function estimated by the Kaplan--Meier product limit.

    ``times`` are the unique observed exit times and ``prob`` the estimate just after
    each of them; the estimate is 1 before the first time point.
    """

    times: FloatArray
    prob: FloatArray

    def __call__(
        self,
        t: ArrayLike,
        left_limit: bool = False,
        beyond: Literal["hold", "error"] = "hold",
    ) -> FloatArray:
        """Evaluate the step function at ``t``.

        Args:
            t: query times.
            left_limit: return ``S(t-)`` instead of ``S(t)``.
            beyond: behaviour for ``t`` beyond the last observed time while the estimate is
                still positive: ``"hold"`` carries the last value forward, ``"error"`` raises.
        """
        q = np.asarray(t, dtype=float)
        if beyond == "error" and self.times.size and self.prob[-1] > 0 and np.any(q > self.times[-1]):
            raise ValueError(f"time must be smaller than largest observed time point: {self.times[-1]}")
        side = "left" if left_limit else "right"
        idx = np.searchsorted(self.times, q, side=side) - 1
        padded = np.concatenate(([1.0], self.prob))
        return padded[idx + 1]


def kaplan_meier(
    time: ArrayLike,
    event: ArrayLike,
    entry: ArrayLike | None = None,
    reverse: bool = False,
) -> KaplanMeier:
    """Kaplan--Meier estimate of the survival (or, with ``reverse``, censoring) function.

    For the censoring distribution, events occurring at the same time as a censoring are
    taken to precede it, so those subjects leave the censoring risk set first.

    Args:
        time: observed exit times.
        event: event indicators.
        entry: optional delayed-entry times; subjects are at risk on ``(entry, time]``.
        reverse: estimate the censoring survival function ``G(t) = P(C > t)``.
    """
    t, e = _as_time_event(time, event)
    if t.size == 0:
        raise ValueError("Kaplan-Meier estimation requires at least one observation")
    a = _as_entry(entry, t.size, t)
    uniq, d, c, n = _km_counts(t, e, a)
    if reverse:
        n = n - d
        d = c
    ratio = np.divide(d, n, out=np.zeros(uniq.size, dtype=float), where=(d != 0) & (n > 0))
    return KaplanMeier(times=uniq.astype(float), prob=np.cumprod(1.0 - ratio))


class CensoringKM:
    """Reverse Kaplan--Meier estimator of the censoring survival function ``G``.

    Fitted on a training reference and used to compute inverse probability of
    censoring weights for held-out data. Delayed entry is handled through ``entry``.
    Without any censored observation ``G`` is identically one.
    """

    def __init__(self, time: ArrayLike, event: ArrayLike, entry: ArrayLike | None = None) -> None:
        t, e = _as_time_event(time, event)
        if t.size == 0:
            raise ValueError("the censoring reference must contain at least one observation")
        self.n = int(t.size)
        self.max_time = float(t.max())
        if e.all():
            self.km = KaplanMeier(times=np.unique(t), prob=np.ones(np.unique(t).size))
        else:
            self.km = kaplan_meier(t, e, entry=entry, reverse=True)

    def __call__(
        self,
        t: ArrayLike,
        left_limit: bool = False,
        beyond: Literal["hold", "error"] = "hold",
    ) -> FloatArray:
        """``G(t)`` (or ``G(t-)``) at the query times."""
        return self.km(t, left_limit=left_limit, beyond=beyond)

    def ipcw_events(self, time: ArrayLike, event: ArrayLike) -> FloatArray:
        """``event_i / G(time_i)``; raises if ``G`` is zero at an event time."""
        t, e = _as_time_event(time, event)
        w = np.zeros(t.size, dtype=float)
        if e.any():
            g = self(t[e])
            if np.any(g <= 0):
                raise ValueError("censoring survival function is zero at one or more event times")
            w[e] = 1.0 / g
        return w


def _resolve_censoring(
    censoring: CensoringKM | None,
    train_time: ArrayLike | None,
    train_event: ArrayLike | None,
    train_entry: ArrayLike | None = None,
) -> CensoringKM:
    if censoring is not None:
        return censoring
    if train_time is None or train_event is None:
        raise ValueError("either a fitted `censoring` estimator or (train_time, train_event) is required")
    return CensoringKM(train_time, train_event, entry=train_entry)


# --------------------------------------------------------------------------- concordance
@dataclass(frozen=True)
class ConcordanceResult:
    """Concordance index with the underlying (unweighted) pair counts."""

    cindex: float
    concordant: int
    discordant: int
    tied_risk: int
    comparable: int


def concordance(
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    weights: ArrayLike | None = None,
    entry: ArrayLike | None = None,
    tied_tol: float = 1e-8,
) -> ConcordanceResult:
    """Weighted concordance over comparable pairs.

    A pair ``(i, j)`` is comparable when ``i`` has an event and ``j`` was still under
    observation after ``time_i`` (``time_j > time_i``, or ``time_j == time_i`` with ``j``
    censored). With delayed entry, ``j`` must also have entered before ``time_i``
    (``entry_j < time_i``). Each comparable pair counts with weight ``weights_i``;
    risk ties (``|risk_i - risk_j| <= tied_tol``) count one half.

    Returns ``nan`` for the index when no comparable pair exists.
    """
    t, e = _as_time_event(time, event)
    r = _as_estimate(risk, t.size, name="risk")
    if r.ndim != 1:
        raise ValueError("risk must be one-dimensional")
    w = np.ones(t.size) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if w.shape[0] != t.size:
        raise ValueError("weights must have the same length as time")
    a = _as_entry(entry, t.size, t)

    anchors_all = np.flatnonzero(e)
    num = 0.0
    den = 0.0
    n_con = n_dis = n_tie = n_cmp = 0
    for start in range(0, anchors_all.size, _PAIR_BLOCK):
        idx = anchors_all[start:start + _PAIR_BLOCK]
        ti = t[idx][:, None]
        comp = (t[None, :] > ti) | ((t[None, :] == ti) & ~e[None, :])
        if a is not None:
            comp &= a[None, :] < ti
        diff = r[idx][:, None] - r[None, :]
        ties = np.abs(diff) <= tied_tol
        con = (diff > 0) & ~ties
        wi = w[idx][:, None]
        num += float(np.sum(wi * (comp & con)) + 0.5 * np.sum(wi * (comp & ties)))
        den += float(np.sum(wi * comp))
        c_ = int(np.sum(comp & con))
        t_ = int(np.sum(comp & ties))
        m_ = int(np.sum(comp))
        n_con += c_
        n_tie += t_
        n_cmp += m_
        n_dis += m_ - c_ - t_
    cindex = num / den if den > 0 else float("nan")
    return ConcordanceResult(cindex=cindex, concordant=n_con, discordant=n_dis, tied_risk=n_tie, comparable=n_cmp)


def harrell_cindex(
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    entry: ArrayLike | None = None,
    tied_tol: float = 1e-8,
) -> float:
    """Harrell's concordance index (unweighted; optional delayed-entry comparability)."""
    return concordance(time, event, risk, entry=entry, tied_tol=tied_tol).cindex


def uno_cindex(
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    train_time: ArrayLike | None = None,
    train_event: ArrayLike | None = None,
    *,
    tau: float | None = None,
    entry: ArrayLike | None = None,
    train_entry: ArrayLike | None = None,
    censoring: CensoringKM | None = None,
    tied_tol: float = 1e-8,
    return_details: bool = False,
) -> float | ConcordanceResult:
    """Uno's IPCW concordance index for right-censored (optionally left-truncated) data.

    Each comparable pair anchored at an event ``i`` receives weight ``G(time_i)^-2`` with
    ``G`` the censoring survival function estimated from the training reference.

    Args:
        time, event, risk: held-out follow-up, event indicators and risk scores.
        train_time, train_event: training reference for the censoring distribution.
        tau: optional truncation time; events at or after ``tau`` do not anchor pairs.
        entry: optional delayed-entry times of the held-out subjects; a subject only
            serves as a comparator for events occurring after its entry.
        train_entry: optional delayed-entry times of the training reference.
        censoring: pre-fitted censoring estimator (overrides the training reference).
        tied_tol: tolerance for tied risk scores.
        return_details: return a :class:`ConcordanceResult` instead of the index.

    Raises:
        ValueError: if the censoring survival function is zero at an anchoring event time.
    """
    t, e = _as_time_event(time, event)
    cens = _resolve_censoring(censoring, train_time, train_event, train_entry)
    anchor = e if tau is None else e & (t < tau)
    w = np.zeros(t.size, dtype=float)
    if anchor.any():
        g = cens(t[anchor])
        if np.any(g <= 0):
            raise ValueError("censoring survival function is zero at one or more event times")
        w[anchor] = 1.0 / np.square(g)
    res = concordance(t, e, risk, weights=w, entry=entry, tied_tol=tied_tol)
    return res if return_details else res.cindex


# --------------------------------------------------------------------------- time-dependent AUC
def _weighted_auc(case_w: FloatArray, is_control: BoolArray, score: FloatArray, tied_tol: float) -> float:
    """AUC between weighted cases and unit-weight controls with half credit for ties."""
    total_case = case_w.sum()
    n_controls = int(is_control.sum())
    if total_case <= 0 or n_controls == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    # consecutive scores within tolerance share one threshold
    new_group = np.concatenate(([True], np.abs(np.diff(s)) > tied_tol))
    group = np.cumsum(new_group) - 1
    n_groups = int(group[-1]) + 1
    g_case = np.bincount(group, weights=case_w[order], minlength=n_groups)
    g_ctrl = np.bincount(group, weights=is_control[order].astype(float), minlength=n_groups)
    ctrl_below = n_controls - np.cumsum(g_ctrl)
    auc = np.sum(g_case * (ctrl_below + 0.5 * g_ctrl))
    return float(auc / (total_case * n_controls))


def cumulative_dynamic_auc(
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    times: ArrayLike,
    train_time: ArrayLike | None = None,
    train_event: ArrayLike | None = None,
    *,
    censoring: CensoringKM | None = None,
    tied_tol: float = 1e-8,
) -> tuple[FloatArray, float]:
    """Cumulative/dynamic time-dependent AUC with IPCW-weighted cases.

    Cases at horizon ``t`` are subjects with an event at or before ``t`` (weight
    ``1/G(time_i)``); controls are subjects still under observation after ``t``.

    Args:
        risk: risk scores, ``(n,)`` or ``(n, len(times))`` for horizon-specific risks
            (for example predicted mortality ``1 - S(t)``).
        times: strictly increasing evaluation horizons.

    Returns:
        ``(auc, mean_auc)``: per-horizon AUC and the summary weighted by the decrease of
        the held-out Kaplan--Meier survival over the horizons (equal to ``auc[0]`` for a
        single horizon). Horizons without cases or controls yield ``nan``.
    """
    t, e = _as_time_event(time, event)
    hz = _as_times(times)
    est = _as_estimate(risk, t.size, hz.size, name="risk")
    cens = _resolve_censoring(censoring, train_time, train_event)
    w_event = np.zeros(t.size)
    case_any = e & (t <= hz[-1])
    if case_any.any():
        g = cens(t[case_any])
        if np.any(g <= 0):
            raise ValueError("censoring survival function is zero at one or more event times")
        w_event[case_any] = 1.0 / g
    scores = np.empty(hz.size, dtype=float)
    for k, h in enumerate(hz):
        is_case = e & (t <= h)
        scores[k] = _weighted_auc(np.where(is_case, w_event, 0.0), t > h, est[:, k], tied_tol)
    if hz.size == 1:
        return scores, float(scores[0])
    s_times = kaplan_meier(t, e)(hz)
    d = -np.diff(np.concatenate(([1.0], s_times)))
    denom = 1.0 - s_times[-1]
    valid = np.isfinite(scores)
    if denom <= 0 or not valid.all():
        mean_auc = float("nan")
    else:
        mean_auc = float(np.sum(scores * d) / denom)
    return scores, mean_auc


# --------------------------------------------------------------------------- Brier score
def brier_score(
    time: ArrayLike,
    event: ArrayLike,
    surv: ArrayLike,
    times: ArrayLike,
    train_time: ArrayLike | None = None,
    train_event: ArrayLike | None = None,
    *,
    censoring: CensoringKM | None = None,
) -> FloatArray:
    """IPCW Brier score at each horizon.

    ``BS(t) = mean_i[ S_i(t)^2 1(time_i <= t, event_i) / G(time_i)
    + (1 - S_i(t))^2 1(time_i > t) / G(t) ]``; subjects censored before ``t`` contribute
    zero. Weights with ``G = 0`` are treated as zero contributions.

    Args:
        surv: predicted survival probabilities at ``times``, shape ``(n, len(times))``.
        times: strictly increasing horizons.
    """
    t, e = _as_time_event(time, event)
    hz = _as_times(times)
    s = _as_estimate(surv, t.size, hz.size, name="surv")
    cens = _resolve_censoring(censoring, train_time, train_event)
    g_t = cens(hz)
    g_y = cens(t)
    with np.errstate(divide="ignore"):
        inv_t = np.where(g_t > 0, 1.0 / np.where(g_t > 0, g_t, 1.0), 0.0)
        inv_y = np.where(g_y > 0, 1.0 / np.where(g_y > 0, g_y, 1.0), 0.0)
    is_case = e[:, None] & (t[:, None] <= hz[None, :])
    is_control = t[:, None] > hz[None, :]
    contrib = np.square(s) * is_case * inv_y[:, None] + np.square(1.0 - s) * is_control * inv_t[None, :]
    return contrib.mean(axis=0)


def integrated_brier_score(
    time: ArrayLike,
    event: ArrayLike,
    surv: ArrayLike,
    times: ArrayLike,
    train_time: ArrayLike | None = None,
    train_event: ArrayLike | None = None,
    *,
    censoring: CensoringKM | None = None,
) -> float:
    """Integrated Brier score: trapezoidal integral of :func:`brier_score` over ``times``
    divided by ``times[-1] - times[0]``. Requires at least two horizons."""
    hz = _as_times(times)
    if hz.size < 2:
        raise ValueError("at least two time points are required for the integrated Brier score")
    bs = brier_score(time, event, surv, hz, train_time, train_event, censoring=censoring)
    return float(trapezoid(bs, hz) / (hz[-1] - hz[0]))


# --------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class CalibrationResult:
    """Recalibration intercept and slope at a fixed horizon."""

    slope: float
    intercept: float
    n_used: int
    converged: bool


def _weighted_logistic(x: FloatArray, y: FloatArray, w: FloatArray, max_iter: int = 100,
                       tol: float = 1e-10) -> tuple[FloatArray, bool]:
    """Newton--Raphson fit of a weighted logistic regression ``y ~ 1 + x``."""
    X = np.column_stack((np.ones_like(x), x))
    beta = np.zeros(2)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        grad = X.T @ (w * (y - p))
        hess = (X * (w * p * (1.0 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return beta, False
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta, True
    return beta, False


def calibration_slope(
    time: ArrayLike,
    event: ArrayLike,
    risk_at_horizon: ArrayLike,
    horizon: float,
    train_time: ArrayLike | None = None,
    train_event: ArrayLike | None = None,
    *,
    censoring: CensoringKM | None = None,
    eps: float = 1e-6,
) -> CalibrationResult:
    """Recalibration slope by IPCW-weighted logistic regression at a horizon.

    The observed status is 1 for an event at or before ``horizon`` (weight
    ``1/G(time_i)``) and 0 for subjects still under observation after ``horizon``
    (weight ``1/G(horizon)``); subjects censored before ``horizon`` are excluded. The
    status is regressed on ``logit(predicted risk)`` with an intercept; a slope of 1
    indicates well-spread predictions, below 1 over-dispersed predictions.

    Args:
        risk_at_horizon: predicted probability of the event by ``horizon``
            (``1 - S(horizon)``).
        eps: predicted risks are clipped to ``[eps, 1 - eps]`` before the logit.
    """
    t, e = _as_time_event(time, event)
    p = _as_estimate(risk_at_horizon, t.size, name="risk_at_horizon").reshape(-1)
    cens = _resolve_censoring(censoring, train_time, train_event)
    is_case = e & (t <= horizon)
    is_control = t > horizon
    used = is_case | is_control
    w = np.zeros(t.size)
    if is_case.any():
        g = cens(t[is_case])
        w[is_case] = np.where(g > 0, 1.0 / np.where(g > 0, g, 1.0), 0.0)
    g_h = float(cens(np.array([horizon]))[0])
    w[is_control] = 1.0 / g_h if g_h > 0 else 0.0
    used &= w > 0
    n_used = int(used.sum())
    y = is_case[used].astype(float)
    if n_used < 3 or y.min() == y.max():
        return CalibrationResult(float("nan"), float("nan"), n_used, False)
    pc = np.clip(p[used], eps, 1.0 - eps)
    x = np.log(pc / (1.0 - pc))
    if np.ptp(x) == 0:
        return CalibrationResult(float("nan"), float("nan"), n_used, False)
    beta, ok = _weighted_logistic(x, y, w[used])
    if not ok:
        logger.debug("calibration logistic regression did not converge (n=%d)", n_used)
    return CalibrationResult(slope=float(beta[1]), intercept=float(beta[0]), n_used=n_used, converged=ok)
