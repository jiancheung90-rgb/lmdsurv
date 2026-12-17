"""Discrete-time survival utilities and survival likelihoods.

* :func:`make_interval_grid` -- cut points for the discrete-time head from training
  event-time quantiles, with clinically fixed horizons forced into the grid.
* :func:`discretize` -- map ``(time, event)`` to interval indices.
* :func:`discrete_nll` / :func:`discrete_nll_torch` -- discrete-time negative
  log-likelihood from per-interval hazard logits.
* :func:`survival_from_hazards`, :func:`interpolate_survival` -- survival curves.
* :func:`cox_ph_loss_torch` -- Breslow partial likelihood with delayed-entry risk sets.
* :func:`ipcw_training_weights` -- inverse probability of censoring weights for a
  weighted training likelihood.

Interval ``k`` (0-based) is ``(cuts[k], cuts[k + 1]]``; ``cuts[0] = 0``. A subject with an
event in interval ``k`` contributes ``prod_{l<k}(1 - h_l) h_k``; a subject censored in
interval ``k`` contributes ``prod_{l<=k}(1 - h_l)``.
"""
from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike, NDArray

from ..config import FORCED_HORIZONS_DAYS, N_INTERVALS
from .metrics import CensoringKM

logger = logging.getLogger("lmdsurv.survival.discrete")

__all__ = [
    "make_interval_grid",
    "discretize",
    "discrete_nll",
    "discrete_nll_torch",
    "hazards_from_logits",
    "survival_from_hazards",
    "survival_from_logits",
    "interpolate_survival",
    "cox_ph_loss_torch",
    "cox_ph_loss",
    "ipcw_training_weights",
]

FloatArray = NDArray[np.float64]


def _upcast(x: torch.Tensor) -> torch.Tensor:
    """Promote half-precision or integer tensors to float32; keep float32/float64."""
    if x.dtype in (torch.float32, torch.float64):
        return x
    return x.float()


# --------------------------------------------------------------------------- grid
def _allocate(n_total: int, counts: list[int]) -> list[int]:
    """Split ``n_total`` intervals across segments proportionally to ``counts``
    (largest-remainder method, at least one interval per segment)."""
    n_seg = len(counts)
    if n_total < n_seg:
        raise ValueError(f"{n_total} intervals cannot cover {n_seg} forced segments")
    alloc = [1] * n_seg
    remaining = n_total - n_seg
    total = float(sum(counts))
    if remaining == 0:
        return alloc
    if total <= 0:
        shares = np.full(n_seg, remaining / n_seg)
    else:
        shares = remaining * np.asarray(counts, dtype=float) / total
    base = np.floor(shares).astype(int)
    rest = remaining - int(base.sum())
    order = np.argsort(-(shares - base), kind="mergesort")
    for k in order[:rest]:
        base[k] += 1
    return [a + int(b) for a, b in zip(alloc, base)]


def make_interval_grid(
    time: ArrayLike,
    event: ArrayLike,
    n_intervals: int = N_INTERVALS,
    forced_horizons: tuple[float, ...] | list[float] = FORCED_HORIZONS_DAYS,
    max_time: float | None = None,
    min_width: float = 1.0,
) -> FloatArray:
    """Cut points ``0 = c_0 < c_1 < ... < c_K`` of the discrete-time grid.

    Forced horizons that lie strictly inside the follow-up range of the training data
    (``0 < h < max_time``) are always cut points. They split follow-up into segments;
    the ``n_intervals`` intervals are allocated to segments in proportion to their
    number of events, and within each segment additional cut points are placed at
    equally spaced quantiles of the uncensored event times falling in that segment.
    Cut points closer than ``min_width`` to an existing cut point are dropped, so heavy
    ties may yield fewer than ``n_intervals`` intervals.

    Args:
        time, event: training follow-up times and event indicators (residual time scale).
        n_intervals: requested number of intervals ``K``.
        forced_horizons: horizons forced into the grid when supported by follow-up.
        max_time: last cut point; defaults to the largest training follow-up time.
        min_width: minimum distance between neighbouring cut points.

    Returns:
        Array of ``K + 1`` increasing cut points starting at 0.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event).astype(bool).reshape(-1)
    if t.size == 0:
        raise ValueError("cannot build an interval grid from an empty training set")
    if n_intervals < 1:
        raise ValueError("n_intervals must be positive")
    t_max = float(t.max()) if max_time is None else float(max_time)
    if t_max <= 0:
        raise ValueError("maximum follow-up must be positive")
    forced = sorted({float(h) for h in forced_horizons if 0.0 < float(h) < t_max - min_width})
    if len(forced) + 1 > n_intervals:
        forced = forced[: max(n_intervals - 1, 0)]
    bounds = [0.0, *forced, t_max]
    ev = t[e & (t > 0) & (t <= t_max)]
    seg_events = [ev[(ev > lo) & (ev <= hi)] for lo, hi in zip(bounds[:-1], bounds[1:])]
    alloc = _allocate(n_intervals, [s.size for s in seg_events])
    cuts: list[float] = list(bounds)
    for (lo, hi), sev, k in zip(zip(bounds[:-1], bounds[1:]), seg_events, alloc):
        if k <= 1:
            continue
        if sev.size == 0:
            inner = np.linspace(lo, hi, k + 1)[1:-1]
        else:
            inner = np.quantile(sev, np.arange(1, k) / k)
        for c in inner:
            c = float(c)
            if lo + min_width <= c <= hi - min_width and all(abs(c - x) >= min_width for x in cuts):
                cuts.append(c)
    grid = np.unique(np.asarray(cuts, dtype=float))
    if grid.size - 1 < n_intervals:
        logger.info("interval grid has %d intervals (requested %d) because of tied event times",
                    grid.size - 1, n_intervals)
    return grid


def discretize(
    time: ArrayLike,
    event: ArrayLike,
    cuts: ArrayLike,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Map follow-up to interval indices.

    Interval ``k`` is ``(cuts[k], cuts[k + 1]]``; times ``<= cuts[0]`` map to interval 0.
    Follow-up beyond the last cut point is administratively censored in the last
    interval (the subject survived the whole grid).

    Returns:
        ``(idx, event_in_grid)`` with ``idx`` in ``[0, K - 1]`` and float event indicators.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=float).reshape(-1)
    c = np.asarray(cuts, dtype=float)
    k = c.size - 1
    if k < 1:
        raise ValueError("cuts must define at least one interval")
    idx = np.searchsorted(c, t, side="left") - 1
    beyond = t > c[-1]
    idx = np.clip(idx, 0, k - 1).astype(np.int64)
    e = np.where(beyond, 0.0, e)
    return idx, e


# --------------------------------------------------------------------------- likelihood
def discrete_nll(
    logits: ArrayLike,
    idx: ArrayLike,
    event: ArrayLike,
    weights: ArrayLike | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> float | FloatArray:
    """Discrete-time negative log-likelihood (numpy) from hazard logits ``(n, K)``.

    With ``weights``, the ``"mean"`` reduction is the weighted mean
    ``sum(w * l) / sum(w)``.
    """
    z = np.asarray(logits, dtype=float)
    i = np.asarray(idx, dtype=np.int64).reshape(-1)
    d = np.asarray(event, dtype=float).reshape(-1)
    n, k = z.shape
    log_h = -np.logaddexp(0.0, -z)        # log sigmoid(z)
    log_1mh = -np.logaddexp(0.0, z)       # log sigmoid(-z) = log(1 - h)
    cum = np.cumsum(log_1mh, axis=1)
    before = np.where(i > 0, cum[np.arange(n), np.maximum(i - 1, 0)], 0.0)
    at_event = log_h[np.arange(n), i]
    at_cens = log_1mh[np.arange(n), i]
    ll = before + d * at_event + (1.0 - d) * at_cens
    loss = -ll
    if weights is not None:
        w = np.asarray(weights, dtype=float).reshape(-1)
        loss = loss * w
        if reduction == "mean":
            sw = w.sum()
            return float(loss.sum() / sw) if sw > 0 else 0.0
    if reduction == "mean":
        return float(loss.mean())
    if reduction == "sum":
        return float(loss.sum())
    return loss


def discrete_nll_torch(
    logits: torch.Tensor,
    idx: torch.Tensor,
    event: torch.Tensor,
    weights: torch.Tensor | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Discrete-time negative log-likelihood (torch, differentiable) from hazard logits.

    Args:
        logits: ``(n, K)`` per-interval hazard logits.
        idx: ``(n,)`` interval index of each subject's follow-up.
        event: ``(n,)`` event indicator within the grid.
        weights: optional ``(n,)`` per-subject weights (e.g. IPCW).
        reduction: ``"mean"`` (weighted mean with weights), ``"sum"`` or ``"none"``.
    """
    z = _upcast(logits)
    i = idx.long().view(-1, 1)
    d = event.to(z.dtype).view(-1)
    log_h = F.logsigmoid(z)
    log_1mh = F.logsigmoid(-z)
    cum = torch.cumsum(log_1mh, dim=1)
    before = torch.gather(cum, 1, (i - 1).clamp(min=0)).view(-1) * (i.view(-1) > 0).to(z.dtype)
    at_event = torch.gather(log_h, 1, i).view(-1)
    at_cens = torch.gather(log_1mh, 1, i).view(-1)
    loss = -(before + d * at_event + (1.0 - d) * at_cens)
    if weights is not None:
        w = weights.to(z.dtype).view(-1)
        loss = loss * w
        if reduction == "mean":
            return loss.sum() / w.sum().clamp(min=torch.finfo(z.dtype).tiny)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


# --------------------------------------------------------------------------- survival curves
def hazards_from_logits(logits: ArrayLike | torch.Tensor) -> FloatArray | torch.Tensor:
    """Per-interval conditional hazards ``sigmoid(logits)``."""
    if isinstance(logits, torch.Tensor):
        return torch.sigmoid(logits)
    z = np.asarray(logits, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def survival_from_hazards(
    hazards: ArrayLike | torch.Tensor, include_zero: bool = True
) -> FloatArray | torch.Tensor:
    """``S(c_k) = prod_{l<=k} (1 - h_l)``.

    Returns shape ``(n, K + 1)`` aligned with the cut points (``S(0) = 1``) when
    ``include_zero``; otherwise ``(n, K)`` aligned with ``cuts[1:]``.
    """
    if isinstance(hazards, torch.Tensor):
        s = torch.cumprod(1.0 - hazards, dim=-1)
        if include_zero:
            s = torch.cat([torch.ones_like(s[..., :1]), s], dim=-1)
        return s
    h = np.asarray(hazards, dtype=float)
    s = np.cumprod(1.0 - h, axis=-1)
    if include_zero:
        s = np.concatenate([np.ones(s.shape[:-1] + (1,)), s], axis=-1)
    return s


def survival_from_logits(
    logits: ArrayLike | torch.Tensor, include_zero: bool = True
) -> FloatArray | torch.Tensor:
    """Survival curve from hazard logits, computed in log space for stability."""
    if isinstance(logits, torch.Tensor):
        s = torch.exp(torch.cumsum(F.logsigmoid(-logits), dim=-1))
        if include_zero:
            s = torch.cat([torch.ones_like(s[..., :1]), s], dim=-1)
        return s
    z = np.asarray(logits, dtype=float)
    s = np.exp(np.cumsum(-np.logaddexp(0.0, z), axis=-1))
    if include_zero:
        s = np.concatenate([np.ones(s.shape[:-1] + (1,)), s], axis=-1)
    return s


def interpolate_survival(
    surv: ArrayLike,
    cuts: ArrayLike,
    times: ArrayLike,
    method: Literal["linear", "step"] = "linear",
) -> FloatArray:
    """Evaluate survival curves defined at the cut points at arbitrary times.

    Args:
        surv: ``(n, K + 1)`` survival at ``cuts`` (``surv[:, 0] = 1`` at ``cuts[0]``) or
            ``(n, K)`` survival at ``cuts[1:]`` (a column of ones is prepended).
        cuts: ``K + 1`` cut points.
        times: query times.
        method: ``"linear"`` interpolates survival linearly within an interval (constant
            event density); ``"step"`` uses the right-continuous step function, i.e. the
            value at the largest cut point ``<= t``.

    Times beyond the last cut point take the last survival value; times before the
    first cut point take 1.
    """
    s = np.asarray(surv, dtype=float)
    c = np.asarray(cuts, dtype=float)
    q = np.atleast_1d(np.asarray(times, dtype=float))
    if s.ndim == 1:
        s = s[None, :]
    if s.shape[1] == c.size - 1:
        s = np.concatenate([np.ones((s.shape[0], 1)), s], axis=1)
    if s.shape[1] != c.size:
        raise ValueError(f"surv has {s.shape[1]} columns but there are {c.size} cut points")
    if method == "step":
        j = np.clip(np.searchsorted(c, q, side="right") - 1, 0, c.size - 1)
        out = s[:, j]
        out[:, q < c[0]] = 1.0
        return out
    if method != "linear":
        raise ValueError(f"unknown interpolation method {method!r}")
    qc = np.clip(q, c[0], c[-1])
    j = np.clip(np.searchsorted(c, qc, side="right") - 1, 0, c.size - 2)
    width = c[j + 1] - c[j]
    frac = np.where(width > 0, (qc - c[j]) / np.where(width > 0, width, 1.0), 0.0)
    out = s[:, j] * (1.0 - frac) + s[:, j + 1] * frac
    out[:, q < c[0]] = 1.0
    return out


# --------------------------------------------------------------------------- Cox
def cox_ph_loss_torch(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    entry: torch.Tensor | None = None,
    reduction: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """Negative Breslow partial log-likelihood with delayed-entry risk sets.

    For each distinct event time ``s`` with ``d_s`` events,
    ``-[sum_{i in D_s} r_i - d_s log sum_{j in R(s)} exp(r_j)]`` where
    ``R(s) = {j : entry_j < s <= time_j}``. Subjects with an event at ``s`` are always
    members of ``R(s)`` (this matters only when an event coincides with entry).

    Args:
        risk: ``(n,)`` log-risk scores.
        time: ``(n,)`` exit times (same scale as ``entry``).
        event: ``(n,)`` event indicators.
        entry: optional ``(n,)`` delayed-entry times; ``None`` means everybody is at risk
            from time zero.
        reduction: ``"mean"`` divides by the number of events, ``"sum"`` returns the total.

    Returns:
        A scalar tensor; zero (attached to the graph) when there is no event.
    """
    r = _upcast(risk.reshape(-1))
    t = time.reshape(-1).to(r.device, torch.float64)
    d = event.reshape(-1).to(r.device).bool()
    n_events = int(d.sum().item())
    if n_events == 0:
        return r.sum() * 0.0
    ev_times = torch.unique(t[d])                                   # (m,)
    at_risk = t.unsqueeze(0) >= ev_times.unsqueeze(1)               # (m, n)
    if entry is not None:
        a = entry.reshape(-1).to(r.device, torch.float64)
        at_risk &= a.unsqueeze(0) < ev_times.unsqueeze(1)
    is_event_at = d.unsqueeze(0) & (t.unsqueeze(0) == ev_times.unsqueeze(1))
    at_risk |= is_event_at
    masked = r.unsqueeze(0).expand_as(at_risk).masked_fill(~at_risk, float("-inf"))
    log_den = torch.logsumexp(masked, dim=1)                        # (m,)
    d_s = is_event_at.sum(dim=1).to(r.dtype)
    sum_r = (r.unsqueeze(0) * is_event_at.to(r.dtype)).sum(dim=1)
    nll = -(sum_r - d_s * log_den).sum()
    return nll / n_events if reduction == "mean" else nll


def cox_ph_loss(
    risk: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    entry: ArrayLike | None = None,
    reduction: Literal["mean", "sum"] = "mean",
) -> float:
    """Numpy wrapper around :func:`cox_ph_loss_torch` (evaluation only)."""
    with torch.no_grad():
        out = cox_ph_loss_torch(
            torch.as_tensor(np.asarray(risk, dtype=np.float64)),
            torch.as_tensor(np.asarray(time, dtype=np.float64)),
            torch.as_tensor(np.asarray(event).astype(bool)),
            None if entry is None else torch.as_tensor(np.asarray(entry, dtype=np.float64)),
            reduction=reduction,
        )
    return float(out)


# --------------------------------------------------------------------------- IPCW
def ipcw_training_weights(
    time: ArrayLike,
    event: ArrayLike,
    horizon: float | None = None,
    scheme: Literal["horizon", "observed"] = "horizon",
    reference_time: ArrayLike | None = None,
    reference_event: ArrayLike | None = None,
    entry: ArrayLike | None = None,
    max_weight: float | None = 20.0,
    normalize: bool = True,
) -> FloatArray:
    """Inverse probability of censoring weights for a weighted training likelihood.

    The censoring survival function ``G`` is estimated by reverse Kaplan--Meier on the
    reference data (defaults to the training data itself).

    Schemes:
        ``"horizon"``: ``1/G(time_i-)`` for events at or before ``horizon``,
        ``1/G(horizon)`` for subjects followed beyond ``horizon`` and 0 for subjects
        censored before ``horizon`` (their information is redistributed).
        ``"observed"``: ``1/G(min(time_i, horizon)-)`` for every subject, so no subject is
        dropped while longer-observed subjects are up-weighted.

    Args:
        time, event: training follow-up and event indicators to be weighted.
        horizon: evaluation horizon; defaults to the largest reference follow-up time.
        reference_time, reference_event: optional data for estimating ``G``.
        entry: delayed-entry times of the training data, used when ``G`` is estimated
            from the training data itself.
        max_weight: upper bound applied to the raw weights (``None`` disables it).
        normalize: rescale the non-zero weights to mean one.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event).astype(bool).reshape(-1)
    rt = t if reference_time is None else np.asarray(reference_time, dtype=float).reshape(-1)
    re = e if reference_event is None else np.asarray(reference_event).astype(bool).reshape(-1)
    ref_entry = entry if reference_time is None else None
    cens = CensoringKM(rt, re, entry=ref_entry)
    tau = float(rt.max()) if horizon is None else float(horizon)

    def inv(g: FloatArray) -> FloatArray:
        return np.where(g > 0, 1.0 / np.where(g > 0, g, 1.0), 0.0)

    if scheme == "horizon":
        w = np.zeros(t.size)
        case = e & (t <= tau)
        ctrl = t > tau
        w[case] = inv(cens(t[case], left_limit=True))
        w[ctrl] = inv(cens(np.array([tau]), left_limit=False))[0]
    elif scheme == "observed":
        w = inv(cens(np.minimum(t, tau), left_limit=True))
    else:
        raise ValueError(f"unknown IPCW scheme {scheme!r}")
    if max_weight is not None:
        w = np.minimum(w, max_weight)
    if normalize:
        nz = w > 0
        if nz.any():
            w = np.where(nz, w / w[nz].mean(), 0.0)
    return w
