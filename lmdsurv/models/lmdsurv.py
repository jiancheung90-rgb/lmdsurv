"""LMD-Surv: Lung Metabolic Dynamics Survival Network.

Data flow for one patient (``v`` = visit, ``r`` = anatomical region)::

    PET/CT crop (+mask) --f_P / f_C--> e^P_vr, e^C_vr                 modality-specific encoders
    g_vr = sigmoid(W_g [e^P, e^C, q, a_r] + b_g)                       gated mid-level fusion
    z_vr = g * W_P e^P + (1 - g) * W_C e^C + W_q q + W_a a_r
    lesion instances: z_v,lesion = attention-pool over instances      permutation invariant
    d_r = [z_0r, z_1r, z_1r - z_0r, (z_1r - z_0r)/(dt + eps),
           z_0r * z_1r, eta(dt), 1 - o_0r, 1 - o_1r]                   response-factorised block
    alpha_r = softmax_r(w^T tanh(W_d d_r)) over regions observed at >= 1 visit
              (training only: observed tokens randomly withheld with prob. region_dropout)
    u = [sum_r alpha_r W_u d_r, s (learned fill where missing), m]
    heads: discrete-time hazards (K intervals), Cox log-risk r = w^T u, auxiliary biomarkers

Optional wide-and-deep biomarker path (``biomarker_skip``; see :class:`LMDSurvConfig`)::

    b = standardise([q~_pre, q~_post, q~_post - q~_pre, absent_pre, absent_post (, clinical)])
    hazard logits  a_k + s * b_k^T u + w_k^T b        risk  r = s * w_r^T u + v^T b
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn

from ..config import CLINICAL_SLOTS, N_INTERVALS, REGIONS
from .batch import DEFAULT_AUX_DIM, DEFAULT_Q_DIM, LESION_REGION, N_VISITS, region_key
from .encoders import AttentionPooling, MeanPooling, ResidualEncoder3d
from .heads import (AuxiliaryBiomarkerHead, BaselineSurvivalHead, CoxHead, DiscreteTimeHead, hazards_to_survival,
                    pre_visit_token_mean)

logger = logging.getLogger("lmdsurv.models.lmdsurv")

TEMPORAL_COMPONENTS = ("baseline", "residual", "change", "velocity", "interaction", "time")
GATE_MODES = ("learned", "pet", "ct")
VISIT_MODES = ("both", "pre", "post")
BASELINE_AUX_INPUTS = ("pre_mean", "pooled")
DAYS_PER_MONTH = 365.25 / 12.0

#: Region whose biomarkers feed the linear biomarker path.
SKIP_REGION = "tumour_burden"
#: Tumour-burden biomarker fields of the linear path and their positions in the ``q`` vector of the
#: ``tumour_burden`` region (layout of :data:`lmdsurv.datasets.Q_FIELDS`; all ``log1p``-transformed).
SKIP_FIELDS: tuple[str, ...] = ("suvmax", "suvpeak", "suvmean", "mtv_ml", "tlg")
SKIP_FIELD_INDEX: tuple[int, ...] = (0, 1, 2, 3, 4)


def config_from_mapping(cls: type, mapping: Mapping | None) -> object:
    """Instantiate dataclass ``cls`` from a (YAML-derived) mapping.

    Lists are converted to tuples for tuple-typed fields; unknown keys are ignored
    with a warning so that shared configuration files can carry other settings.
    """
    mapping = dict(mapping or {})
    names = {f.name: f for f in fields(cls)}
    kwargs = {}
    for key, value in mapping.items():
        if key not in names:
            continue
        if isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    unknown = sorted(set(mapping) - set(names))
    if unknown:
        logger.warning("%s: ignoring unknown settings %s", cls.__name__, unknown)
    return cls(**kwargs)


@dataclass
class LMDSurvConfig:
    """Architecture and ablation settings of :class:`LMDSurv`.

    Ablation switches: ``regions`` (drop regions), ``gate_mode`` (``"pet"`` forces
    ``g = 1``, ``"ct"`` forces ``g = 0``), ``temporal_components`` (drop terms of the
    response-factorised block), ``use_missing_flags``, ``region_pooling`` /
    ``lesion_pooling`` (``"attention"`` or ``"mean"``), ``use_biomarkers``,
    ``use_region_embedding``, ``use_clinical`` and ``visits`` (``"pre"`` or ``"post"``
    restricts the model to one visit).

    ``region_dropout`` (default 0, off) regularises the anatomical attention: in training mode
    each temporal-region token observed at >= 1 visit is withheld from the attention softmax
    (treated as unobserved in the attention mask only; its missingness flags in the temporal
    block are unchanged) independently per patient with this probability. A patient whose
    observed tokens would all be withheld keeps one of them, chosen uniformly at random. The
    mask is never altered in evaluation mode.

    ``baseline_aux_head`` (default false, off) adds :class:`BaselineSurvivalHead`, a
    discrete-time head with ``baseline_aux_intervals`` intervals for overall survival from the
    pretreatment scan, trained on pretreatment-only samples (``data.baseline_aux``, see
    :mod:`lmdsurv.train.pretreatment`); it is output as ``baseline_hazard_logits`` and never
    enters the landmark predictions. Its input (``baseline_aux_input``) is the mean of the
    observed pretreatment region tokens (``"pre_mean"``, embedding size ``embed_dim``) or the
    region-pooled temporal block recomputed with the post-treatment visit masked
    (``"pooled"``, size ``patient_dim``); ``baseline_aux_hidden > 0`` adds a hidden layer.

    Wide-and-deep biomarker path (all off by default; the module structure, parameters and outputs of
    the default model are unchanged):

    * ``biomarker_skip``: a patient-level vector ``b`` (:meth:`LMDSurv.biomarker_features`, layout
      :meth:`LMDSurv.biomarker_feature_names`) enters a purely linear layer (no hidden units) whose
      output is added to the discrete-time hazard logits (interval-specific coefficients,
      ``a_k + b_k^T u + w_k^T b``) and to the Cox log-risk (``r = w_r^T u + v^T b``). ``b`` holds the
      ``log1p`` tumour-burden SUVmax, SUVpeak, SUVmean, MTV and TLG at the pretreatment and the
      post-treatment visit (the training-fold-standardised entries of ``tumour_burden/q``), their
      post-minus-pre differences, and two indicators of an absent tumour burden at an imaged visit
      (no residual FDG-avid lesion), whose biomarkers are set to the value of zero burden; every entry
      is then standardised with training-fold statistics (:meth:`LMDSurv.fit_biomarker_skip`).
      Requires the ``tumour_burden`` region and ``visits="both"``.
    * ``biomarker_skip_clinical``: additionally append the clinical slots (standardised values, zero
      when missing, and the missingness indicators) to ``b``.
    * ``biomarker_skip_dropout``: dropout probability applied to ``b`` in training mode.
    * ``deep_path_scale``: factor ``s`` multiplying the contribution of the patient representation to
      the hazard logits and the Cox risk (``a_k + s b_k^T u``, ``s w_r^T u``; the intercepts and the
      auxiliary heads are unaffected). Values below 1 let the linear biomarker path dominate early in
      training; the default 1 leaves the model unchanged.
    """

    regions: tuple[str, ...] = REGIONS
    pet_channels: int = 1
    ct_channels: int = 1
    encoder_widths: tuple[int, ...] = (16, 32, 64, 128)
    encoder_depths: tuple[int, ...] = (1, 1, 2, 1)
    encoder_dropout: float = 0.0
    gradient_checkpointing: bool = False
    q_dim: int = DEFAULT_Q_DIM
    embed_dim: int = 64
    lesion_attention_dim: int = 32
    attention_dim: int = 64
    patient_dim: int = 128
    n_rbf: int = 4
    time_unit_days: float = DAYS_PER_MONTH
    rbf_centres: tuple[float, ...] | None = None
    velocity_eps: float = 0.1
    temporal_norm: bool = True
    n_clinical: int = len(CLINICAL_SLOTS)
    n_intervals: int = N_INTERVALS
    aux_dim: int = DEFAULT_AUX_DIM
    aux_hidden: int = 64
    dropout: float = 0.1
    gate_mode: str = "learned"
    temporal_components: tuple[str, ...] = TEMPORAL_COMPONENTS
    use_missing_flags: bool = True
    region_pooling: str = "attention"
    lesion_pooling: str = "attention"
    use_biomarkers: bool = True
    use_region_embedding: bool = True
    use_clinical: bool = True
    visits: str = "both"
    region_dropout: float = 0.0
    baseline_aux_head: bool = False
    baseline_aux_input: str = "pre_mean"
    baseline_aux_hidden: int = 0
    baseline_aux_intervals: int = N_INTERVALS
    biomarker_skip: bool = False
    biomarker_skip_clinical: bool = False
    biomarker_skip_dropout: float = 0.0
    deep_path_scale: float = 1.0

    def __post_init__(self) -> None:
        self.regions = tuple(self.regions)
        unknown = [r for r in self.regions if r not in REGIONS]
        if unknown or not self.regions:
            raise ValueError(f"regions must be a non-empty subset of {REGIONS}; got {self.regions}")
        if self.gate_mode not in GATE_MODES:
            raise ValueError(f"gate_mode must be one of {GATE_MODES}")
        if self.visits not in VISIT_MODES:
            raise ValueError(f"visits must be one of {VISIT_MODES}")
        self.temporal_components = tuple(self.temporal_components)
        bad = [c for c in self.temporal_components if c not in TEMPORAL_COMPONENTS]
        if bad or not self.temporal_components:
            raise ValueError(f"temporal_components must be a non-empty subset of {TEMPORAL_COMPONENTS}")
        for name in ("region_pooling", "lesion_pooling"):
            if getattr(self, name) not in ("attention", "mean"):
                raise ValueError(f"{name} must be 'attention' or 'mean'")
        if self.rbf_centres is not None:
            self.rbf_centres = tuple(float(c) for c in self.rbf_centres)
            self.n_rbf = len(self.rbf_centres)
        self.region_dropout = float(self.region_dropout)
        if not 0.0 <= self.region_dropout < 1.0:
            raise ValueError(f"region_dropout must be in [0, 1); got {self.region_dropout}")
        for name in ("biomarker_skip", "biomarker_skip_clinical"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be true or false; got {value!r}")
            setattr(self, name, bool(value))
        self.biomarker_skip_dropout = float(self.biomarker_skip_dropout)
        if not 0.0 <= self.biomarker_skip_dropout < 1.0:
            raise ValueError(f"biomarker_skip_dropout must be in [0, 1); got {self.biomarker_skip_dropout}")
        self.deep_path_scale = float(self.deep_path_scale)
        if not (np.isfinite(self.deep_path_scale) and self.deep_path_scale >= 0.0):
            raise ValueError(f"deep_path_scale must be a non-negative number; got {self.deep_path_scale}")
        if self.biomarker_skip:
            if SKIP_REGION not in self.regions:
                raise ValueError(f"biomarker_skip requires the {SKIP_REGION!r} region")
            if self.visits != "both":
                raise ValueError("biomarker_skip requires visits='both'")
            if self.q_dim <= max(SKIP_FIELD_INDEX):
                raise ValueError(f"biomarker_skip requires q_dim > {max(SKIP_FIELD_INDEX)}")
        elif self.biomarker_skip_clinical or self.biomarker_skip_dropout > 0:
            raise ValueError("biomarker_skip_clinical and biomarker_skip_dropout require biomarker_skip")
        if self.baseline_aux_input not in BASELINE_AUX_INPUTS:
            raise ValueError(f"baseline_aux_input must be one of {BASELINE_AUX_INPUTS}")
        if self.baseline_aux_head and self.visits == "post":
            raise ValueError("baseline_aux_head needs the pretreatment visit (visits != 'post')")

    @classmethod
    def from_mapping(cls, mapping: Mapping | None) -> "LMDSurvConfig":
        return config_from_mapping(cls, mapping)  # type: ignore[return-value]

    def to_dict(self) -> dict:
        return asdict(self)


class ElapsedTimeEmbedding(nn.Module):
    """``eta(dt) = [log(1 + dt), exp(-kappa_m (dt - mu_m)^2)_m]`` with ``dt`` in ``time_unit_days``.

    Centres ``mu_m`` and widths ``kappa_m`` are buffers; :meth:`fit` places the centres
    at quantiles of training visit intervals and sets ``kappa_m = 1 / (2 s^2)`` with
    ``s`` the mean spacing between adjacent centres.
    """

    def __init__(self, n_rbf: int = 4, time_unit_days: float = DAYS_PER_MONTH,
                 centres: Sequence[float] | None = None) -> None:
        super().__init__()
        self.time_unit_days = float(time_unit_days)
        if centres is None:
            centres = np.linspace(2.0, 7.0, n_rbf) if n_rbf > 1 else [4.0]
        mu = torch.as_tensor(np.asarray(centres, dtype=np.float32)[:n_rbf])
        self.register_buffer("centres", mu)
        self.register_buffer("kappa", self._kappa(mu))
        self.out_dim = 1 + int(mu.numel())

    @staticmethod
    def _kappa(mu: torch.Tensor, min_spacing: float = 0.25) -> torch.Tensor:
        if mu.numel() > 1:
            spacing = float(torch.diff(torch.sort(mu).values).mean())
        else:
            spacing = 1.0
        spacing = max(spacing, min_spacing)
        return torch.full_like(mu, 1.0 / (2.0 * spacing ** 2))

    @torch.no_grad()
    def fit(self, dt_days: Sequence[float] | np.ndarray | torch.Tensor) -> None:
        """Place RBF centres at quantiles of the training visit intervals (days)."""
        dt = np.asarray(torch.as_tensor(dt_days, dtype=torch.float64).cpu(), dtype=np.float64)
        dt = dt[np.isfinite(dt)] / self.time_unit_days
        if dt.size == 0:
            raise ValueError("no finite visit intervals to fit the time embedding")
        m = self.centres.numel()
        probs = np.linspace(0.0, 1.0, m + 2)[1:-1]
        mu = torch.as_tensor(np.quantile(dt, probs), dtype=self.centres.dtype, device=self.centres.device)
        self.centres.copy_(mu)
        self.kappa.copy_(self._kappa(mu).to(self.kappa.device))
        logger.info("time embedding centres (units of %.2f d): %s", self.time_unit_days,
                    np.round(mu.cpu().numpy(), 3).tolist())

    def scaled(self, dt_days: torch.Tensor) -> torch.Tensor:
        return dt_days.float().clamp_min(0.0) / self.time_unit_days

    def forward(self, dt_days: torch.Tensor) -> torch.Tensor:
        t = self.scaled(dt_days).unsqueeze(-1)
        rbf = torch.exp(-self.kappa * (t - self.centres) ** 2)
        return torch.cat([torch.log1p(t), rbf], dim=-1)


class GatedFusion(nn.Module):
    """Gated PET/CT fusion of one visit-region: ``z = g*W_P e^P + (1-g)*W_C e^C + W_q q + W_a a``."""

    def __init__(self, enc_dim: int, q_dim: int, n_regions: int, embed_dim: int,
                 gate_mode: str = "learned", use_biomarkers: bool = True,
                 use_region_embedding: bool = True) -> None:
        super().__init__()
        self.gate_mode = gate_mode
        self.use_biomarkers = use_biomarkers
        self.use_region_embedding = use_region_embedding
        self.n_regions = n_regions
        gate_in = 2 * enc_dim + (q_dim if use_biomarkers else 0) + (n_regions if use_region_embedding else 0)
        self.gate = nn.Linear(gate_in, embed_dim) if gate_mode == "learned" else None
        self.proj_pet = nn.Linear(enc_dim, embed_dim, bias=False) if gate_mode != "ct" else None
        self.proj_ct = nn.Linear(enc_dim, embed_dim, bias=False) if gate_mode != "pet" else None
        self.proj_q = nn.Linear(q_dim, embed_dim, bias=False) if use_biomarkers else None
        self.region_embedding = nn.Embedding(n_regions, embed_dim) if use_region_embedding else None
        self.bias = nn.Parameter(torch.zeros(embed_dim))
        self.enc_dim = enc_dim

    def forward(self, e_pet: torch.Tensor | None, e_ct: torch.Tensor | None, q: torch.Tensor,
                region_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fused embeddings [M, embed_dim] and the mean gate value per row [M]."""
        m = region_index.shape[0]
        z = self.bias.expand(m, -1)
        if self.gate_mode == "learned":
            assert e_pet is not None and e_ct is not None and self.gate is not None
            parts = [e_pet, e_ct]
            if self.use_biomarkers:
                parts.append(q.to(e_pet.dtype))
            if self.use_region_embedding:
                parts.append(nn.functional.one_hot(region_index, self.n_regions).to(e_pet.dtype))
            g = torch.sigmoid(self.gate(torch.cat(parts, dim=-1)))
            z = z + g * self.proj_pet(e_pet) + (1.0 - g) * self.proj_ct(e_ct)
            gate_mean = g.float().mean(-1)
        elif self.gate_mode == "pet":
            assert e_pet is not None and self.proj_pet is not None
            z = z + self.proj_pet(e_pet)
            gate_mean = torch.ones(m, device=z.device)
        else:
            assert e_ct is not None and self.proj_ct is not None
            z = z + self.proj_ct(e_ct)
            gate_mean = torch.zeros(m, device=z.device)
        if self.proj_q is not None:
            z = z + self.proj_q(q.to(z.dtype))
        if self.region_embedding is not None:
            z = z + self.region_embedding(region_index).to(z.dtype)
        return z, gate_mean


class LMDSurv(nn.Module):
    """Time-aware multimodal survival network for paired pre/post-treatment FDG PET/CT.

    ``forward(batch)`` takes the batch layout of :mod:`lmdsurv.models.batch` and returns::

        hazard_logits     [B, K]   discrete-time hazard logits
        survival          [B, K]   S(u_k) on the interval grid
        risk              [B]      Cox log-risk r = w^T u (no intercept)
        aux               [B, A]   auxiliary biomarker predictions
        region_attention  [B, R]   anatomical attention weights (zeros outside the attention mask)
        region_eligible   [B, R]   region observed at >= 1 visit
        region_attention_mask [B, R] tokens entering the attention softmax (``region_eligible``
                                   minus the tokens withheld by ``region_dropout`` in training)
        gate              [B, V, R] mean fusion gate per observed visit-region (NaN if absent)
        lesion_attention  [B, V, N] lesion-instance pooling weights (if lesion region used)
        embedding         [B, P]   patient representation u
        baseline_hazard_logits [B, K'] pretreatment-scan OS hazard logits (``baseline_aux_head``)

    With ``biomarker_skip`` the outputs also hold ``biomarker_input`` [B, S] (standardised ``b``),
    ``skip_risk`` [B] (``v^T b``) and ``skip_hazard_logits`` [B, K] (``w_k^T b``), which are already
    included in ``risk`` and ``hazard_logits``.
    """

    objective = "discrete_time"

    def __init__(self, config: LMDSurvConfig | Mapping | None = None) -> None:
        super().__init__()
        if not isinstance(config, LMDSurvConfig):
            config = LMDSurvConfig.from_mapping(config)
        self.config = cfg = config
        self.regions = cfg.regions
        self.region_ids = {r: REGIONS.index(r) for r in cfg.regions}
        use_pet = cfg.gate_mode != "ct"
        use_ct = cfg.gate_mode != "pet"
        enc_kwargs = dict(widths=cfg.encoder_widths, depths=cfg.encoder_depths, mask_as_input=True,
                          dropout=cfg.encoder_dropout, gradient_checkpointing=cfg.gradient_checkpointing)
        self.pet_encoder = ResidualEncoder3d(cfg.pet_channels, **enc_kwargs) if use_pet else None
        self.ct_encoder = ResidualEncoder3d(cfg.ct_channels, **enc_kwargs) if use_ct else None
        enc_dim = int(cfg.encoder_widths[-1])
        self.fusion = GatedFusion(enc_dim, cfg.q_dim, len(REGIONS), cfg.embed_dim, cfg.gate_mode,
                                  cfg.use_biomarkers, cfg.use_region_embedding)
        if LESION_REGION in cfg.regions:
            self.lesion_pool: nn.Module | None = (
                AttentionPooling(cfg.embed_dim, cfg.lesion_attention_dim)
                if cfg.lesion_pooling == "attention" else MeanPooling(cfg.embed_dim))
        else:
            self.lesion_pool = None
        self.time_embedding = ElapsedTimeEmbedding(cfg.n_rbf, cfg.time_unit_days, cfg.rbf_centres)
        n_state = sum(c in cfg.temporal_components for c in TEMPORAL_COMPONENTS[:5])
        d_dim = n_state * cfg.embed_dim
        if "time" in cfg.temporal_components:
            d_dim += self.time_embedding.out_dim
        if cfg.use_missing_flags:
            d_dim += N_VISITS
        self.d_dim = d_dim
        self.temporal_norm = nn.LayerNorm(d_dim) if cfg.temporal_norm else nn.Identity()
        if cfg.region_pooling == "attention":
            self.region_pool: nn.Module = AttentionPooling(d_dim, cfg.attention_dim, out_dim=cfg.patient_dim)
        else:
            self.region_pool = MeanPooling(d_dim, out_dim=cfg.patient_dim)
        clin_dim = 2 * cfg.n_clinical if cfg.use_clinical else 0
        self.clinical_fill = nn.Parameter(torch.zeros(cfg.n_clinical)) if cfg.use_clinical else None
        self.u_dim = cfg.patient_dim + clin_dim
        self.dropout = nn.Dropout(cfg.dropout)
        self.hazard_head = DiscreteTimeHead(self.u_dim, cfg.n_intervals)
        self.cox_head = CoxHead(self.u_dim)
        self.aux_head = AuxiliaryBiomarkerHead(self.u_dim, cfg.aux_dim, cfg.aux_hidden, cfg.dropout)
        self.skip_dim = len(self.biomarker_feature_names()) if cfg.biomarker_skip else 0
        if cfg.biomarker_skip:
            n_fields = len(SKIP_FIELD_INDEX)
            self.register_buffer("skip_absent_value", torch.zeros(n_fields))
            self.register_buffer("skip_mean", torch.zeros(self.skip_dim))
            self.register_buffer("skip_sd", torch.ones(self.skip_dim))
            self.skip_dropout = nn.Dropout(cfg.biomarker_skip_dropout)
            self.skip_hazard = nn.Linear(self.skip_dim, cfg.n_intervals, bias=False)
            self.skip_cox = nn.Linear(self.skip_dim, 1, bias=False)
            nn.init.zeros_(self.skip_hazard.weight)
            nn.init.zeros_(self.skip_cox.weight)
        self.baseline_aux_head = (
            BaselineSurvivalHead(cfg.embed_dim if cfg.baseline_aux_input == "pre_mean" else cfg.patient_dim,
                                 cfg.baseline_aux_intervals, cfg.baseline_aux_hidden, cfg.dropout)
            if cfg.baseline_aux_head else None)

    # ----------------------------------------------------------------- utilities
    def fit_time_embedding(self, dt_days: Sequence[float] | np.ndarray | torch.Tensor) -> None:
        """Place elapsed-time RBF centres at quantiles of training-fold visit intervals."""
        self.time_embedding.fit(dt_days)

    # ------------------------------------------------------- linear biomarker path
    @property
    def uses_biomarker_skip(self) -> bool:
        """Whether the linear biomarker path is part of the model."""
        return bool(self.config.biomarker_skip)

    def biomarker_feature_names(self) -> list[str]:
        """Names of the entries of the linear-path vector ``b`` in order."""
        names = [f"{kind}_{f}" for kind in ("pre", "post", "change") for f in SKIP_FIELDS]
        names += ["burden_absent_pre", "burden_absent_post"]
        if self.config.biomarker_skip_clinical:
            # slots beyond CLINICAL_SLOTS come from data.extra_patient_features (n_clinical > 14)
            slots = [CLINICAL_SLOTS[i] if i < len(CLINICAL_SLOTS) else f"extra{i - len(CLINICAL_SLOTS)}"
                     for i in range(self.config.n_clinical)]
            names += [f"clinical_{c}" for c in slots]
            names += [f"clinical_{c}_missing" for c in slots]
        return names

    @torch.no_grad()
    def set_burden_reference(self, q_mean: Sequence[float], q_sd: Sequence[float]) -> None:
        """Store the standardised value of zero tumour burden from training-fold ``q`` statistics.

        ``q_mean`` / ``q_sd`` are the training-fold mean and standard deviation of the transformed
        ``tumour_burden`` biomarker fields (``FoldStatistics.q_mean["tumour_burden"]``); for the
        ``log1p`` fields of the linear path zero burden maps to ``(log1p(0) - mean) / sd``.
        """
        mean = torch.as_tensor(np.asarray(q_mean, dtype=np.float32)[list(SKIP_FIELD_INDEX)])
        sd = torch.as_tensor(np.asarray(q_sd, dtype=np.float32)[list(SKIP_FIELD_INDEX)])
        self.skip_absent_value.copy_(((0.0 - mean) / sd).to(self.skip_absent_value))

    @torch.no_grad()
    def fit_biomarker_standardisation(self, features: torch.Tensor) -> None:
        """Set the standardisation of ``b`` from raw training-fold vectors [N, skip_dim].

        Entries with (near) zero spread, such as a structurally missing clinical slot, keep unit scale.
        """
        x = torch.as_tensor(features, dtype=torch.float64).reshape(-1, self.skip_dim)
        if x.shape[0] == 0:
            raise ValueError("no training vectors to standardise the biomarker path")
        mean = x.mean(0)
        sd = x.std(0, unbiased=False)
        sd = torch.where(torch.isfinite(sd) & (sd > 1e-6), sd, torch.ones_like(sd))
        self.skip_mean.copy_(mean.to(self.skip_mean))
        self.skip_sd.copy_(sd.to(self.skip_sd))

    def fit_biomarker_skip(self, q_mean: Sequence[float], q_sd: Sequence[float],
                           batches: Iterable[Mapping[str, torch.Tensor]]) -> torch.Tensor:
        """Fit the training-fold statistics of the linear biomarker path.

        Sets the zero-burden reference (:meth:`set_burden_reference`) and then the standardisation of
        ``b`` (:meth:`fit_biomarker_standardisation`) from the raw vectors of the training ``batches``.
        Returns the raw training vectors [N, skip_dim].
        """
        self.set_burden_reference(q_mean, q_sd)
        rows = [self.biomarker_features(batch, standardise=False).float().cpu() for batch in batches]
        if not rows:
            raise ValueError("no training batches to fit the biomarker path")
        raw = torch.cat(rows, 0)
        self.fit_biomarker_standardisation(raw)
        return raw

    def biomarker_features(self, batch: Mapping[str, torch.Tensor], standardise: bool = True) -> torch.Tensor:
        """Patient-level vector ``b`` [B, skip_dim] of the linear path (layout in :class:`LMDSurvConfig`).

        A visit counts as imaged when any region of the model is observed at it; an imaged visit
        without an observed tumour burden has no FDG-avid lesion and takes the zero-burden values,
        whereas a visit that was not imaged keeps zeros (the training-fold mean).
        """
        if not self.uses_biomarker_skip:
            raise RuntimeError("biomarker_skip is disabled")
        q = batch[region_key(SKIP_REGION, "q")][..., list(SKIP_FIELD_INDEX)].float()      # [B, V, F]
        observed = batch[region_key(SKIP_REGION, "observed")].bool()                      # [B, V]
        imaged = torch.stack([batch[region_key(r, "observed")].bool() for r in self.regions], 0).any(0)
        absent = imaged & ~observed
        fill = self.skip_absent_value.to(q).expand_as(q)
        q = torch.where(absent.unsqueeze(-1), fill, q * observed.unsqueeze(-1).to(q.dtype))
        parts = [q[:, 0], q[:, 1], q[:, 1] - q[:, 0], absent.to(q.dtype)]
        if self.config.biomarker_skip_clinical:
            missing = batch["clinical_missing"].bool()
            values = torch.nan_to_num(batch["clinical"].float()).masked_fill(missing, 0.0)
            parts += [values, missing.to(q.dtype)]
        b = torch.cat(parts, dim=-1)
        if standardise:
            b = (b - self.skip_mean) / self.skip_sd
        return b

    def _region_token_dropout(self, eligible: torch.Tensor) -> torch.Tensor:
        """Attention mask with observed tokens withheld with probability ``region_dropout``.

        Each eligible token of each patient is dropped independently; a patient that would lose
        every eligible token keeps one of them, chosen uniformly at random. Both random draws are
        made unconditionally so that the random-number stream does not depend on the data.
        """
        p = self.config.region_dropout
        drop = torch.rand(eligible.shape, device=eligible.device) < p
        keep = eligible & ~drop
        lost = eligible.any(-1) & ~keep.any(-1)                                   # [B]
        scores = torch.rand(eligible.shape, device=eligible.device).masked_fill(~eligible, -1.0)
        rescue = nn.functional.one_hot(scores.argmax(-1), eligible.shape[-1]).bool() & lost.unsqueeze(-1)
        return keep | rescue

    def _visit_filter(self, observed: torch.Tensor) -> torch.Tensor:
        if self.config.visits == "pre":
            observed = observed.clone()
            observed[:, 1] = False
        elif self.config.visits == "post":
            observed = observed.clone()
            observed[:, 0] = False
        return observed

    def _encode_rows(self, items: list[dict]) -> None:
        """Encode selected crops of all items, grouping equal crop shapes into one pass.

        Each item holds ``pet``, ``ct``, ``mask`` with rows ``[M_i, C, D, H, W]``; the
        embeddings are written back as ``e_pet`` / ``e_ct`` (``None`` if the stream is off).
        """
        groups: dict[tuple[int, ...], list[dict]] = {}
        for item in items:
            if item["mask"].shape[0] > 0:
                groups.setdefault(tuple(item["mask"].shape[2:]), []).append(item)
            item["e_pet"] = item["e_ct"] = None
        for group in groups.values():
            sizes = [it["mask"].shape[0] for it in group]
            mask = torch.cat([it["mask"] for it in group], 0)
            if self.pet_encoder is not None:
                e = self.pet_encoder(torch.cat([it["pet"] for it in group], 0), mask)
                for it, chunk in zip(group, torch.split(e, sizes)):
                    it["e_pet"] = chunk
            if self.ct_encoder is not None:
                e = self.ct_encoder(torch.cat([it["ct"] for it in group], 0), mask)
                for it, chunk in zip(group, torch.split(e, sizes)):
                    it["e_ct"] = chunk

    def _fuse(self, item: dict, device: torch.device) -> torch.Tensor:
        m = item["mask"].shape[0]
        index = torch.full((m,), item["region_index"], dtype=torch.long, device=device)
        z, gate = self.fusion(item["e_pet"], item["e_ct"], item["q"], index)
        item["gate_rows"] = gate
        return z

    # ------------------------------------------------------------------- forward
    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cfg = self.config
        dt = batch["dt"]
        device = dt.device
        b = dt.shape[0]
        items: list[dict] = []
        for region in self.regions:
            observed = self._visit_filter(batch[region_key(region, "observed")].bool())
            pet = batch[region_key(region, "pet")]
            ct = batch[region_key(region, "ct")]
            mask = batch[region_key(region, "mask")]
            q = batch[region_key(region, "q")]
            if region == LESION_REGION:
                n = pet.shape[2]
                valid = batch[region_key(region, "instance_valid")].bool() & observed.unsqueeze(-1)
                # An observed visit without any lesion instance is encoded as one empty
                # (all-zero) instance, giving a learned "no residual lesion" state.
                empty = observed & ~valid.any(-1)
                valid = valid.clone()
                valid[..., 0] = valid[..., 0] | empty
                sel = valid.reshape(-1)
                keep = (~empty).reshape(-1, 1).repeat(1, n).reshape(-1)[sel]
                k_img = keep.view(-1, 1, 1, 1, 1).to(pet.dtype)
                rows = {
                    "pet": pet.reshape(-1, *pet.shape[3:])[sel] * k_img,
                    "ct": ct.reshape(-1, *ct.shape[3:])[sel] * k_img,
                    "mask": mask.reshape(-1, *mask.shape[3:])[sel] * k_img,
                    "q": q.reshape(-1, q.shape[-1])[sel] * keep.view(-1, 1).to(q.dtype),
                }
                item = dict(region=region, sel=sel, valid=valid, observed=observed, n=n, **rows)
            else:
                sel = observed.reshape(-1)
                item = dict(region=region, sel=sel, observed=observed,
                            pet=pet.reshape(-1, *pet.shape[2:])[sel],
                            ct=ct.reshape(-1, *ct.shape[2:])[sel],
                            mask=mask.reshape(-1, *mask.shape[2:])[sel],
                            q=q.reshape(-1, q.shape[-1])[sel])
            item["region_index"] = self.region_ids[region]
            items.append(item)

        self._encode_rows(items)

        z_regions, obs_regions, gates = [], [], []
        lesion_attention = None
        for item in items:
            observed = item["observed"]
            if item["mask"].shape[0] > 0:
                z_rows = self._fuse(item, device)
            else:
                z_rows = torch.zeros(0, cfg.embed_dim, device=device)
                item["gate_rows"] = torch.zeros(0, device=device)
            if item["region"] == LESION_REGION:
                n = item["n"]
                z_inst = z_rows.new_zeros(b * N_VISITS * n, cfg.embed_dim)
                z_inst[item["sel"]] = z_rows
                z_inst = z_inst.view(b, N_VISITS, n, cfg.embed_dim)
                pooled, weights = self.lesion_pool(z_inst, item["valid"])
                z_vis = pooled * observed.unsqueeze(-1).to(pooled.dtype)
                lesion_attention = weights
                g_inst = torch.full((b * N_VISITS * n,), float("nan"), device=device)
                g_inst[item["sel"]] = item["gate_rows"].float()
                gate_vis = torch.nanmean(g_inst.view(b, N_VISITS, n), dim=-1)
            else:
                z_vis = z_rows.new_zeros(b * N_VISITS, cfg.embed_dim)
                z_vis[item["sel"]] = z_rows
                z_vis = z_vis.view(b, N_VISITS, cfg.embed_dim)
                gate_vis = torch.full((b * N_VISITS,), float("nan"), device=device)
                gate_vis[item["sel"]] = item["gate_rows"].float()
                gate_vis = gate_vis.view(b, N_VISITS)
            z_regions.append(z_vis)
            obs_regions.append(observed)
            gates.append(gate_vis)

        z = torch.stack(z_regions, dim=1)                         # [B, R, V, E]
        obs = torch.stack(obs_regions, dim=1)                     # [B, R, V]
        d = self._temporal_features(z, obs, dt)                   # [B, R, d_dim]
        eligible = obs.any(-1)                                    # [B, R]
        attn_mask = (self._region_token_dropout(eligible) if self.training and cfg.region_dropout > 0
                     else eligible)
        u_img, alpha = self.region_pool(self.temporal_norm(d), attn_mask)
        parts = [u_img]
        if cfg.use_clinical:
            missing = batch["clinical_missing"].bool()
            values = torch.nan_to_num(batch["clinical"].to(u_img.dtype))
            filled = torch.where(missing, self.clinical_fill.to(u_img.dtype).expand_as(values), values)
            parts += [filled, missing.to(u_img.dtype)]
        u = torch.cat(parts, dim=-1)
        h = self.dropout(u)
        h_surv = h * cfg.deep_path_scale if cfg.deep_path_scale != 1.0 else h
        hazard_logits = self.hazard_head(h_surv)
        risk = self.cox_head(h_surv)
        skip: dict[str, torch.Tensor] = {}
        if cfg.biomarker_skip:
            b = self.biomarker_features(batch)
            b_in = self.skip_dropout(b).to(hazard_logits.dtype)
            skip_hazard = self.skip_hazard(b_in)
            skip_risk = self.skip_cox(b_in).squeeze(-1)
            hazard_logits = hazard_logits + skip_hazard
            risk = risk + skip_risk
            skip = {"biomarker_input": b, "skip_risk": skip_risk, "skip_hazard_logits": skip_hazard}
        out = {
            "hazard_logits": hazard_logits,
            "survival": hazards_to_survival(hazard_logits),
            "risk": risk,
            "aux": self.aux_head(h),
            "region_attention": alpha,
            "region_eligible": eligible,
            "region_attention_mask": attn_mask,
            "gate": torch.stack(gates, dim=-1),
            "embedding": u,
        }
        if lesion_attention is not None:
            out["lesion_attention"] = lesion_attention
        if self.baseline_aux_head is not None:
            out["baseline_hazard_logits"] = self.baseline_aux_head(self._pretreatment_representation(z, obs, dt))
        out.update(skip)
        return out

    def _pretreatment_representation(self, z: torch.Tensor, obs: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Input of the baseline-survival head from pretreatment tokens only (post-treatment masked)."""
        if self.config.baseline_aux_input == "pre_mean":
            return pre_visit_token_mean(z, obs)
        pre_obs = obs.clone()
        pre_obs[:, :, 1] = False
        pre_z = z * pre_obs.unsqueeze(-1).to(z.dtype)
        d = self._temporal_features(pre_z, pre_obs, dt)
        pooled, _ = self.region_pool(self.temporal_norm(d), pre_obs.any(-1))
        return pooled

    def _temporal_features(self, z: torch.Tensor, obs: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Response-factorised temporal block over the two visits of every region."""
        cfg = self.config
        comps = cfg.temporal_components
        z0, z1 = z[:, :, 0], z[:, :, 1]
        parts = []
        if "baseline" in comps:
            parts.append(z0)
        if "residual" in comps:
            parts.append(z1)
        if "change" in comps or "velocity" in comps:
            delta = z1 - z0
            if "change" in comps:
                parts.append(delta)
            if "velocity" in comps:
                scaled_dt = self.time_embedding.scaled(dt).to(delta.dtype)
                parts.append(delta / (scaled_dt + cfg.velocity_eps).view(-1, 1, 1))
        if "interaction" in comps:
            parts.append(z0 * z1)
        r = z.shape[1]
        if "time" in comps:
            eta = self.time_embedding(dt).to(z.dtype)
            parts.append(eta.unsqueeze(1).expand(-1, r, -1))
        if cfg.use_missing_flags:
            parts.append((~obs).to(z.dtype))
        return torch.cat(parts, dim=-1)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Number of (trainable) parameters of ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


__all__ = [
    "BASELINE_AUX_INPUTS", "DAYS_PER_MONTH", "ElapsedTimeEmbedding", "GatedFusion", "LMDSurv", "LMDSurvConfig",
    "SKIP_FIELDS", "SKIP_FIELD_INDEX", "SKIP_REGION", "TEMPORAL_COMPONENTS", "config_from_mapping",
    "count_parameters",
]
