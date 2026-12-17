"""Survival and auxiliary prediction heads, and conversions between survival outputs."""
from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


class DiscreteTimeHead(nn.Module):
    """Discrete-time hazard head ``h_k = sigmoid(a_k + b_k^T u)`` with interval-specific weights.

    Returns the hazard logits ``[B, K]``; the interval-specific coefficients permit
    non-proportional effects across the residual follow-up.
    """

    def __init__(self, in_dim: int, n_intervals: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, n_intervals)
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.constant_(self.linear.bias, -2.0)
        self.n_intervals = n_intervals

    @torch.no_grad()
    def init_baseline(self, hazards: torch.Tensor) -> None:
        """Set intercepts ``a_k`` to ``logit`` of empirical per-interval hazards [K]."""
        h = hazards.to(self.linear.bias).clamp(1e-3, 1 - 1e-3)
        self.linear.bias.copy_(torch.log(h) - torch.log1p(-h))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.linear(u)


class CoxHead(nn.Module):
    """Scalar log-risk ``r = w^T u`` without intercept (partial likelihood is shift invariant)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, 1, bias=False)
        nn.init.normal_(self.linear.weight, std=0.01)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.linear(u).squeeze(-1)


class AuxiliaryBiomarkerHead(nn.Module):
    """Regression of quantitative PET biomarkers and their changes from the patient embedding."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            self.net = nn.Linear(in_dim, out_dim)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


class BaselineSurvivalHead(nn.Module):
    """Discrete-time hazard head for overall survival from the pretreatment scan.

    Auxiliary task of the baseline-eligible cohort: maps a pretreatment-only representation
    ``x`` to hazard logits ``[B, K]`` on its own interval grid (time origin at the pretreatment
    scan) via ``LayerNorm -> dropout -> [Linear -> SiLU -> dropout] -> DiscreteTimeHead``; the
    hidden layer is present when ``hidden_dim > 0``.
    """

    def __init__(self, in_dim: int, n_intervals: int, hidden_dim: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        if n_intervals < 1:
            raise ValueError("BaselineSurvivalHead needs at least one interval")
        layers: list[nn.Module] = [nn.LayerNorm(in_dim), nn.Dropout(dropout)]
        out_in = in_dim
        if hidden_dim > 0:
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
            out_in = hidden_dim
        self.body = nn.Sequential(*layers)
        self.hazard = DiscreteTimeHead(out_in, n_intervals)
        self.n_intervals = n_intervals

    @torch.no_grad()
    def init_baseline(self, hazards: torch.Tensor) -> None:
        """Set the interval intercepts to ``logit`` of empirical per-interval hazards [K]."""
        self.hazard.init_baseline(hazards)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hazard(self.body(x))


def pre_visit_token_mean(z: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Mean of the observed pretreatment region tokens.

    Args:
        z: [B, R, V, E] fused visit-region embeddings (visit 0 = pretreatment).
        observed: [B, R, V] visit-region observation flags.

    Returns:
        [B, E] masked mean over regions of ``z[:, :, 0]`` (zeros without an observed token).
    """
    m = observed[:, :, 0].to(z.dtype).unsqueeze(-1)
    return (z[:, :, 0] * m).sum(1) / m.sum(1).clamp_min(1.0)


# ----------------------------------------------------------------------------- conversions
def hazards_to_survival(hazard_logits: torch.Tensor) -> torch.Tensor:
    """Survival ``S(u_k) = prod_{l<=k} (1 - h_l)`` [B, K] from hazard logits [B, K]."""
    return torch.exp(torch.cumsum(F.logsigmoid(-hazard_logits.float()), dim=-1))


def cumulative_hazard_risk(hazard_logits: torch.Tensor) -> torch.Tensor:
    """Scalar risk ``-log S(u_K)`` (discrete cumulative hazard over the whole grid)."""
    return -F.logsigmoid(-hazard_logits.float()).sum(dim=-1)


def survival_from_outputs(outputs: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
    """Survival curve [B, K] on the interval grid, if the model provides one."""
    if "survival" in outputs:
        return outputs["survival"]
    if "hazard_logits" in outputs:
        return hazards_to_survival(outputs["hazard_logits"])
    return None


def risk_from_outputs(outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Scalar risk score [B] used for concordance (higher means earlier death)."""
    if "risk" in outputs:
        return outputs["risk"].float()
    if "hazard_logits" in outputs:
        return cumulative_hazard_risk(outputs["hazard_logits"])
    raise KeyError("model outputs contain neither 'risk' nor 'hazard_logits'")
