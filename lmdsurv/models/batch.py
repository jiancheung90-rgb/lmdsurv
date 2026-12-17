"""Batch layout shared by the datasets, the models and the trainer.

A batch is a flat ``dict[str, torch.Tensor]``. Image inputs are keyed per anatomical
region as ``"<region>/<field>"`` (see :func:`region_key`), every other entry is
patient-level. ``B`` is the batch size, ``V`` the number of imaging visits
(``len(config.VISITS) == 2``: pretreatment, post-treatment), ``N`` the padded number of
lesion instances, ``Q`` the biomarker-vector length, ``C`` the number of image channels
per modality (normally 1) and ``D, H, W`` the crop size of the region.

Region-level entries (``r`` in :data:`lmdsurv.config.REGIONS`)::

    "<r>/pet"        float  [B, V, C, D, H, W]     PET crop in (clipped) SUV
    "<r>/ct"         float  [B, V, C, D, H, W]     CT crop, windowed and z-normalised
    "<r>/mask"       float  [B, V, 1, D, H, W]     binary region / lesion-union mask
    "<r>/q"          float  [B, V, Q]              standardised quantitative biomarkers
    "<r>/observed"   bool   [B, V]                 visit-region observation indicator o_ivr
    "<r>/region_id"  long   [B]                    index of ``r`` in ``config.REGIONS``

The ``lesion`` region carries one crop per connected lesion instance::

    "lesion/pet", "lesion/ct", "lesion/mask"  [B, V, N, C, D, H, W]
    "lesion/q"                                [B, V, N, Q]
    "lesion/observed"                         bool [B, V]     visit observed (an observed
                                              post-treatment scan without residual lesion
                                              is ``True`` with no valid instance)
    "lesion/instance_valid"                   bool [B, V, N]  real (non-padding) instances

Unobserved or padded entries hold zeros. Patient-level entries::

    "dt"                float [B]       days between the two visits
    "clinical"          float [B, 14]   standardised clinical slots (config.CLINICAL_SLOTS);
                                        values at missing slots are ignored
    "clinical_missing"  bool  [B, 14]   missingness indicators

Survival targets (residual time scale, origin at the post-treatment landmark)::

    "interval"     long  [B]     discrete-time interval index in ``[0, K)`` of the residual
                                 event / censoring time
    "event"        float [B]     residual event indicator (1 = death)
    "time"         float [B]     residual time in days (``Y - L``)
    "entry"        float [B]     landmark time ``L`` in days from baseline (delayed entry)
    "aux_target"   float [B, A]  auxiliary biomarker targets (standardised)
    "aux_mask"     bool  [B, A]  availability of each auxiliary target
    "ipcw_weight"  float [B]     optional inverse-probability-of-censoring weights
    "index"        long  [B]     optional dataset row index (for writing predictions)
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence

import torch

from ..config import CLINICAL_SLOTS, N_INTERVALS, REGIONS, VISITS

logger = logging.getLogger("lmdsurv.models.batch")

Batch = dict[str, torch.Tensor]

IMAGE_FIELDS = ("pet", "ct", "mask")
REGION_FIELDS = ("pet", "ct", "mask", "q", "observed", "region_id")
LESION_REGION = "lesion"
N_VISITS = len(VISITS)
N_CLINICAL = len(CLINICAL_SLOTS)

#: Default biomarker-vector length per visit-region (SUVmax, SUVpeak, SUVmean, MTV, TLG,
#: lesion count, mean CT density, region volume) after per-fold standardisation.
DEFAULT_Q_DIM = 8
#: Default auxiliary targets: post-treatment SUVpeak, MTV, TLG and their changes.
DEFAULT_AUX_DIM = 6

PATIENT_KEYS = ("dt", "clinical", "clinical_missing")
TARGET_KEYS = ("interval", "event", "time", "entry", "aux_target", "aux_mask")
OPTIONAL_KEYS = ("ipcw_weight", "index")


def region_key(region: str, field: str) -> str:
    """Batch key of ``field`` for anatomical ``region``."""
    return f"{region}/{field}"


def batch_size(batch: Mapping[str, torch.Tensor]) -> int:
    """Number of patients in ``batch``."""
    return int(batch["dt"].shape[0])


def batch_to_device(batch: Mapping[str, torch.Tensor], device: torch.device | str,
                    non_blocking: bool = True) -> Batch:
    """Move every tensor of ``batch`` to ``device`` (non-tensors are passed through)."""
    out: Batch = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=non_blocking) if torch.is_tensor(value) else value
    return out


def validate_batch(batch: Mapping[str, torch.Tensor], regions: Sequence[str] = REGIONS,
                   require_targets: bool = False) -> None:
    """Check presence and leading shapes of the documented keys; raise ``ValueError``."""
    missing = [k for k in PATIENT_KEYS if k not in batch]
    if require_targets:
        missing += [k for k in TARGET_KEYS if k not in batch]
    for region in regions:
        missing += [region_key(region, f) for f in REGION_FIELDS if region_key(region, f) not in batch]
        if region == LESION_REGION and region_key(region, "instance_valid") not in batch:
            missing.append(region_key(region, "instance_valid"))
    if missing:
        raise ValueError(f"batch is missing keys: {sorted(missing)}")
    b = batch_size(batch)
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] != b:
            raise ValueError(f"batch key {key!r} has leading dimension {value.shape[0]}, expected {b}")
    for region in regions:
        obs = batch[region_key(region, "observed")]
        if tuple(obs.shape) != (b, N_VISITS):
            raise ValueError(f"{region}/observed must have shape [B, {N_VISITS}], got {tuple(obs.shape)}")
        pet = batch[region_key(region, "pet")]
        expected_dim = 7 if region == LESION_REGION else 6
        if pet.dim() != expected_dim:
            raise ValueError(f"{region}/pet must be {expected_dim}-D, got shape {tuple(pet.shape)}")


def collate_samples(samples: Sequence[Mapping[str, torch.Tensor]]) -> Batch:
    """Stack per-patient samples (no leading batch dimension) into a batch.

    Lesion entries (``lesion/pet``, ``lesion/ct``, ``lesion/mask``, ``lesion/q``,
    ``lesion/instance_valid``) carry a variable instance dimension at position 1
    (after the visit axis) and are zero-padded to the largest instance count. Keys that
    are absent from any sample are dropped; non-tensor values are collected into lists.
    """
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    keys = set(samples[0].keys())
    for s in samples[1:]:
        keys &= set(s.keys())
    out: dict = {}
    lesion_keys = {region_key(LESION_REGION, f) for f in ("pet", "ct", "mask", "q", "instance_valid")}
    for key in sorted(keys):
        values = [s[key] for s in samples]
        if not torch.is_tensor(values[0]):
            out[key] = list(values)
            continue
        if key in lesion_keys:
            n_max = max(1, max(int(v.shape[1]) for v in values))
            padded = []
            for v in values:
                pad = n_max - int(v.shape[1])
                if pad > 0:
                    shape = list(v.shape)
                    shape[1] = pad
                    v = torch.cat([v, v.new_zeros(shape)], dim=1)
                padded.append(v)
            values = padded
        out[key] = torch.stack(values, dim=0)
    return out


def _interval_index(time: torch.Tensor, cuts: torch.Tensor) -> torch.Tensor:
    """Interval index of ``time`` for interior cut points ``cuts`` (``K - 1`` values)."""
    return torch.bucketize(time, cuts, right=False).clamp_(0, cuts.numel())


def make_synthetic_batch(
    batch_size: int,
    device: torch.device | str = "cpu",
    *,
    regions: Iterable[str] = REGIONS,
    n_lesions: int = 3,
    organ_size: int = 16,
    lesion_size: int = 12,
    q_dim: int = DEFAULT_Q_DIM,
    aux_dim: int = DEFAULT_AUX_DIM,
    n_intervals: int = N_INTERVALS,
    pet_channels: int = 1,
    ct_channels: int = 1,
    seed: int = 0,
    with_ipcw: bool = True,
) -> Batch:
    """Random batch following the documented layout, with a learnable survival signal.

    Residual survival is exponential with a log-hazard proportional to the mean
    post-treatment tumour-burden PET intensity, so a model can fit the data. The batch
    exercises the observation edge cases: a post-treatment scan without residual lesion
    (lesion observed, no instance; tumour burden unobserved), a region unobserved at both
    visits, a region observed at one visit only, missing clinical slots, and padded
    lesion instances.
    """
    regions = tuple(regions)
    gen = torch.Generator().manual_seed(seed)
    b, v = batch_size, N_VISITS

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen)

    # Patient-level latent "residual disease" score driving PET intensity and hazard.
    severity = randn(b)
    no_residual = torch.zeros(b, dtype=torch.bool)
    if b >= 2:
        no_residual[1] = True
    batch: Batch = {}

    for region in regions:
        rid = REGIONS.index(region)
        if region == LESION_REGION:
            size, lead = lesion_size, (b, v, n_lesions)
        else:
            size, lead = organ_size, (b, v)
        spatial = (size, size, size)
        mask = (rand(*lead, 1, *spatial) > 0.5).float()
        level = (1.0 + severity.clamp(min=-0.9)).view(b, *([1] * (len(lead) - 1 + 4)))
        if region in (LESION_REGION, "tumour_burden"):
            visit_scale = torch.tensor([1.5, 1.0]).view(1, v, *([1] * (len(lead) - 2 + 4)))
            pet = (rand(*lead, pet_channels, *spatial) + level * visit_scale) * mask
        else:
            pet = rand(*lead, pet_channels, *spatial)
        ct = randn(*lead, ct_channels, *spatial)
        q = randn(*lead, q_dim)
        q[..., 0] = severity.view(b, *([1] * (len(lead) - 1)))
        observed = torch.ones(b, v, dtype=torch.bool)
        if region == LESION_REGION:
            valid = torch.ones(b, v, n_lesions, dtype=torch.bool)
            if n_lesions > 1:
                valid[0, :, -1] = False  # padded instance slot
            valid[no_residual, 1] = False  # observed post-treatment scan, no residual lesion
            batch[region_key(region, "instance_valid")] = valid
            keep = valid.view(b, v, n_lesions, 1, 1, 1, 1).float()
            pet, ct, mask = pet * keep, ct * keep, mask * keep
            q = q * valid.unsqueeze(-1).float()
        else:
            if region == "tumour_burden":
                observed[no_residual, 1] = False
            if region == "heart" and b >= 3:
                observed[2, :] = False  # absent at both visits
            if region == "mediastinum" and b >= 4:
                observed[3, 0] = False  # observed at one visit only
            keep = observed.view(b, v, 1, 1, 1, 1).float()
            pet, ct, mask = pet * keep, ct * keep, mask * keep
            q = q * observed.unsqueeze(-1).float()
        batch[region_key(region, "pet")] = pet
        batch[region_key(region, "ct")] = ct
        batch[region_key(region, "mask")] = mask
        batch[region_key(region, "q")] = q
        batch[region_key(region, "observed")] = observed
        batch[region_key(region, "region_id")] = torch.full((b,), rid, dtype=torch.long)

    batch["dt"] = 90.0 + 60.0 * rand(b)
    clinical = randn(b, N_CLINICAL)
    clinical_missing = rand(b, N_CLINICAL) < 0.15
    clinical_missing[:, CLINICAL_SLOTS.index("smoking")] = True
    batch["clinical"] = clinical.masked_fill(clinical_missing, 0.0)
    batch["clinical_missing"] = clinical_missing

    # Residual survival: exponential, median about 1.5 years at average severity.
    rate = math.log(2.0) / 550.0 * torch.exp(0.8 * severity)
    event_time = -torch.log(rand(b).clamp_min(1e-6)) / rate
    censor_time = 200.0 + 1600.0 * rand(b)
    time = torch.minimum(event_time, censor_time)
    event = (event_time <= censor_time).float()
    if b >= 2 and event.sum() == 0:
        event[0] = 1.0
    cuts = torch.linspace(0.0, 1800.0, n_intervals + 1)[1:-1]
    batch["time"] = time
    batch["event"] = event
    batch["interval"] = _interval_index(time, cuts)
    batch["entry"] = 120.0 + batch["dt"] + 30.0 * rand(b)
    aux = randn(b, aux_dim)
    aux[:, 0] = severity
    aux_mask = rand(b, aux_dim) > 0.1
    batch["aux_target"] = aux.masked_fill(~aux_mask, 0.0)
    batch["aux_mask"] = aux_mask
    if with_ipcw:
        batch["ipcw_weight"] = 0.5 + rand(b)
    batch["index"] = torch.arange(b, dtype=torch.long)
    return batch_to_device(batch, device, non_blocking=False)
