"""Survival objectives: discrete-time likelihood, delayed-entry Cox and auxiliary terms
(plus an optional entropy penalty on the anatomical attention of LMD-Surv and an optional
IPCW-weighted cross-entropy of the predicted mortality at fixed horizons).

All losses are evaluated in float32 regardless of autocast precision.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .heads import survival_from_outputs

logger = logging.getLogger("lmdsurv.models.losses")

OBJECTIVES = ("discrete_time",)


def _zero_like_graph(t: torch.Tensor) -> torch.Tensor:
    """A zero scalar attached to the graph of ``t`` (keeps backward well defined)."""
    return t.float().sum() * 0.0


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return values.mean()
    return (values * weights.float()).mean()


def discrete_time_nll(hazard_logits: torch.Tensor, interval: torch.Tensor, event: torch.Tensor,
                      weights: torch.Tensor | None = None) -> torch.Tensor:
    """Negative log-likelihood of the discrete-time hazard model.

    For a subject with event in interval ``k`` the likelihood is
    ``prod_{l<k}(1 - h_l) * h_k``; for a subject censored in interval ``k`` it is
    ``prod_{l<=k}(1 - h_l)``.

    Args:
        hazard_logits: [B, K] logits of the conditional hazards.
        interval: [B] interval index in ``[0, K)``.
        event: [B] event indicator.
        weights: optional [B] per-subject weights (e.g. inverse probability of censoring);
            the weighted contributions are averaged over the batch.
    """
    logits = hazard_logits.float()
    k = logits.shape[-1]
    idx = interval.long().clamp(0, k - 1)
    ev = event.float()
    log_surv = F.logsigmoid(-logits)          # log(1 - h_l)
    log_haz = F.logsigmoid(logits)            # log h_l
    steps = torch.arange(k, device=logits.device).unsqueeze(0)
    before = (steps < idx.unsqueeze(1)).float()
    at = (steps == idx.unsqueeze(1)).float()
    ll = (before * log_surv).sum(-1)
    ll = ll + (at * (ev.unsqueeze(1) * log_haz + (1.0 - ev.unsqueeze(1)) * log_surv)).sum(-1)
    return _weighted_mean(-ll, weights)


def cox_partial_nll(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
                    entry: torch.Tensor | None = None) -> torch.Tensor:
    """Negative Breslow partial log-likelihood with delayed entry, averaged over events.

    ``L = -sum_{i: event} [r_i - log sum_{j in R_i} exp(r_j)]`` with risk set
    ``R_i = {j : entry_j < T_i <= T_j}``. ``time`` and ``entry`` must share the same time
    origin (e.g. both in days from baseline). Tied event times share one risk set
    (Breslow). Without ``entry`` all subjects enter at time zero.
    """
    r = risk.float().reshape(-1)
    t = time.float().reshape(-1)
    ev = event.float().reshape(-1)
    n_events = ev.sum()
    if n_events.item() == 0:
        return _zero_like_graph(r)
    at_risk = t.unsqueeze(0) >= t.unsqueeze(1)                     # [i, j]: T_j >= T_i
    if entry is not None:
        at_risk = at_risk & (entry.float().reshape(-1).unsqueeze(0) < t.unsqueeze(1))
    at_risk = at_risk | torch.eye(len(r), dtype=torch.bool, device=r.device)
    log_denominator = torch.logsumexp(r.unsqueeze(0).masked_fill(~at_risk, float("-inf")), dim=1)
    return -((r - log_denominator) * ev).sum() / n_events


def left_truncated_cox_nll(risk: torch.Tensor, residual_time: torch.Tensor, event: torch.Tensor,
                           entry: torch.Tensor) -> torch.Tensor:
    """Delayed-entry Cox loss for landmark data on the original (since-baseline) time scale.

    Subjects enter the risk set at the landmark ``entry`` (days from baseline) and leave
    at ``entry + residual_time``.
    """
    stop = entry.float() + residual_time.float()
    return cox_partial_nll(risk, stop, event, entry=entry)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared error over available targets (``mask`` true); zero if none available."""
    pred = prediction.float()
    tgt = torch.nan_to_num(target.float())
    if mask is None:
        mask = torch.isfinite(target)
    m = mask.to(pred.dtype)
    denom = m.sum()
    if denom.item() == 0:
        return _zero_like_graph(pred)
    return (((pred - tgt) ** 2) * m).sum() / denom


def attention_entropy_deficit(attention: torch.Tensor, mask: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Mean entropy deficit ``log(n_i) - H(alpha_i)`` of attention distributions over masked tokens.

    ``H(alpha_i) = -sum_{r in mask_i} alpha_ir log alpha_ir`` and ``n_i`` is the number of tokens in
    ``mask_i``; the deficit is zero for uniform attention (and for a single token) and approaches
    ``log(n_i)`` when the attention collapses onto one token. The mean is taken over the rows with
    at least one token (zero, attached to the graph, when there is none).

    Args:
        attention: [B, R] attention weights (zero outside ``mask``; rows sum to one over ``mask``).
        mask: [B, R] tokens that entered the softmax.
        eps: lower bound inside the logarithm (finite values and gradients for vanishing weights).
    """
    alpha = attention.float()
    m = mask.bool()
    p = alpha * m.to(alpha.dtype)
    log_p = torch.log(torch.where(m, p.clamp_min(eps), torch.ones_like(p)))
    entropy = -(p * log_p).sum(-1)
    n = m.sum(-1)
    rows = (n > 0).to(alpha.dtype)
    deficit = torch.log(n.clamp_min(1).to(alpha.dtype)) - entropy
    return (deficit * rows).sum() / rows.sum().clamp_min(1.0)


#: Batch keys of the fixed-horizon targets (see :func:`horizon_bce`).
HORIZON_KEYS = ("horizon_status", "horizon_weight", "horizon_interp")


def horizon_bce(survival: torch.Tensor, status: torch.Tensor, weight: torch.Tensor, interp: torch.Tensor,
                eps: float = 1e-6) -> torch.Tensor:
    """IPCW-weighted binary cross-entropy of the predicted mortality at fixed horizons.

    For horizon ``u_h`` the predicted mortality is ``1 - S(u_h)`` with ``S(u_h)`` interpolated from
    the interval-grid curve, ``S(u_h) = sum_j interp[h, j] * S(c_j)`` over the cut points
    ``c_0 = 0 < c_1 < ... < c_K`` (``S(c_0) = 1``). The loss is the sum over horizons of the
    weighted mean ``sum_i w_ih BCE_ih / sum_i w_ih``; patients with zero weight (censored before
    ``u_h``) do not contribute, and a horizon without any weighted patient contributes zero.

    Args:
        survival: [B, K] survival at the cut points ``c_1 .. c_K``.
        status: [B, H] observed status at each horizon (1 = died by ``u_h``).
        weight: [B, H] non-negative inverse-probability-of-censoring weights (0 = excluded).
        interp: [H, K + 1] or [B, H, K + 1] interpolation weights over ``c_0 .. c_K``.
        eps: probabilities are clamped to ``[eps, 1 - eps]`` inside the logarithms.
    """
    s = survival.float()
    s_full = torch.cat([torch.ones_like(s[:, :1]), s], dim=-1)                  # [B, K + 1]
    w_interp = interp.float()
    if w_interp.dim() == 2:
        s_h = s_full @ w_interp.t()                                              # [B, H]
    else:
        s_h = (s_full.unsqueeze(1) * w_interp).sum(-1)
    mortality = (1.0 - s_h).clamp(eps, 1.0 - eps)
    y = status.float()
    bce = -(y * torch.log(mortality) + (1.0 - y) * torch.log1p(-mortality))
    w = weight.float().clamp_min(0.0)
    denom = w.sum(0)                                                             # [H]
    per_horizon = (w * bce).sum(0) / denom.clamp_min(1e-12)
    per_horizon = torch.where(denom > 0, per_horizon, torch.zeros_like(per_horizon))
    return per_horizon.sum() + _zero_like_graph(s)


def l2_penalty(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    """Sum of squared parameter values."""
    params = [p for p in parameters if p.requires_grad]
    if not params:
        return torch.zeros(())
    return sum((p.float() ** 2).sum() for p in params)  # type: ignore[return-value]


@dataclass
class LossConfig:
    """Weights of the composite training objective.

    ``J = lambda_dt * L_DT + lambda_cox * L_Cox + lambda_aux * L_aux + lambda_wd * ||theta||^2``
    ``lambda_wd`` defaults to zero because decoupled weight decay is
    applied by the optimiser. ``lambda_attention_entropy > 0`` (default 0, off) adds
    ``lambda_attention_entropy * mean_i(log(n_i) - H(alpha_i))``, the entropy deficit of the
    anatomical attention over the ``n_i`` tokens in its mask
    (:func:`attention_entropy_deficit`; term ``attn_entropy``), for models that return
    ``region_attention``.

    ``lambda_horizon > 0`` (default 0, off) adds ``lambda_horizon * L_horizon``
    (:func:`horizon_bce`; term ``horizon``): the IPCW-weighted binary cross-entropy of the predicted
    mortality ``1 - S(u)`` against the observed status at each horizon ``u`` in ``horizon_days``
    (default 1 and 2 years), summed over horizons. It needs a survival curve in the outputs and the
    batch entries ``horizon_status``, ``horizon_weight`` and ``horizon_interp``, which the trainer
    attaches (weights from the training fold's reverse Kaplan--Meier censoring distribution; patients
    censored before ``u`` have weight 0).
    """

    lambda_dt: float = 1.0
    lambda_cox: float = 0.5
    lambda_aux: float = 0.1
    lambda_wd: float = 0.0
    ipcw: bool = False
    lambda_attention_entropy: float = 0.0
    lambda_horizon: float = 0.0
    horizon_days: tuple[float, ...] = (365.25, 730.5)
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lambda_attention_entropy = float(self.lambda_attention_entropy)
        if not (math.isfinite(self.lambda_attention_entropy) and self.lambda_attention_entropy >= 0):
            raise ValueError("lambda_attention_entropy must be a non-negative number")
        self.lambda_horizon = float(self.lambda_horizon)
        if not (math.isfinite(self.lambda_horizon) and self.lambda_horizon >= 0):
            raise ValueError("lambda_horizon must be a non-negative number")
        days = self.horizon_days
        self.horizon_days = tuple(float(d) for d in ((days,) if isinstance(days, (int, float)) else days))
        if not self.horizon_days or any(not (math.isfinite(d) and d > 0) for d in self.horizon_days):
            raise ValueError("horizon_days must be a non-empty list of positive numbers")
        if len(set(self.horizon_days)) != len(self.horizon_days):
            raise ValueError("horizon_days must not repeat a horizon")

    @classmethod
    def from_mapping(cls, mapping: Mapping | None) -> "LossConfig":
        mapping = dict(mapping or {})
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in mapping.items() if k in known}
        unknown = {k: v for k, v in mapping.items() if k not in known}
        if unknown:
            logger.warning("ignoring unknown loss settings: %s", sorted(unknown))
        return cls(**kwargs, extra=unknown)


@dataclass
class LossOutput:
    """Total objective and its detached components (for logging)."""

    total: torch.Tensor
    terms: dict[str, float]


def compute_objective(outputs: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
                      objective: str, cfg: LossConfig | None = None,
                      model: nn.Module | None = None) -> LossOutput:
    """Composite training objective for a model's ``outputs`` on ``batch``.

    Args:
        outputs: model outputs (``hazard_logits``, ``risk``, ``aux`` ...).
        batch: batch with survival targets (see :mod:`lmdsurv.models.batch`).
        objective: ``"discrete_time"`` (``model.objective``).
        cfg: loss weights.
        model: needed only when ``cfg.lambda_wd > 0``.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")
    cfg = cfg or LossConfig()
    weights = batch.get("ipcw_weight") if cfg.ipcw else None
    if cfg.ipcw and weights is None:
        raise KeyError("ipcw=True but the batch has no 'ipcw_weight'")
    terms: dict[str, torch.Tensor] = {}
    total: torch.Tensor | None = None

    def add(name: str, value: torch.Tensor, weight: float) -> None:
        nonlocal total
        terms[name] = value
        if weight != 0.0:
            total = value * weight if total is None else total + value * weight

    add("dt_nll", discrete_time_nll(outputs["hazard_logits"], batch["interval"], batch["event"],
                                    weights), cfg.lambda_dt)
    if "risk" in outputs and cfg.lambda_cox > 0:
        add("cox", left_truncated_cox_nll(outputs["risk"], batch["time"], batch["event"],
                                          batch["entry"]), cfg.lambda_cox)
    if "aux" in outputs and cfg.lambda_aux > 0 and "aux_target" in batch:
        add("aux", masked_mse(outputs["aux"], batch["aux_target"], batch.get("aux_mask")), cfg.lambda_aux)
    if cfg.lambda_wd > 0:
        if model is None:
            raise ValueError("lambda_wd > 0 requires the model")
        add("l2", l2_penalty(model.parameters()), cfg.lambda_wd)
    if cfg.lambda_attention_entropy > 0:
        mask = outputs.get("region_attention_mask", outputs.get("region_eligible"))
        if "region_attention" not in outputs or mask is None:
            raise KeyError("lambda_attention_entropy > 0 requires 'region_attention' and its mask in the outputs")
        add("attn_entropy", attention_entropy_deficit(outputs["region_attention"], mask),
            cfg.lambda_attention_entropy)
    if cfg.lambda_horizon > 0:
        surv = survival_from_outputs(outputs)
        if surv is None:
            raise KeyError("lambda_horizon > 0 requires a survival curve in the model outputs")
        missing = [k for k in HORIZON_KEYS if k not in batch]
        if missing:
            raise KeyError(f"lambda_horizon > 0 but the batch has no {missing}")
        add("horizon", horizon_bce(surv, batch["horizon_status"], batch["horizon_weight"],
                                   batch["horizon_interp"]), cfg.lambda_horizon)
    assert total is not None
    return LossOutput(total=total, terms={k: float(v.detach()) for k, v in terms.items()})
