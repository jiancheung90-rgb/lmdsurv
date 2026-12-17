"""Conservative, label-preserving PET/CT augmentation applied on the GPU to whole batches.

Every visit-region crop (and every lesion-instance crop) receives its own small rigid
transform — a rotation of at most ``max_rotation_deg`` about each axis and a translation of
at most ``max_translation_vox`` voxels per axis — applied identically to its PET, CT and mask
(trilinear for images, nearest neighbour for masks). Optional flips are restricted to axes
other than the left-right axis, so laterality (ipsilateral / contralateral lung) is never
changed. Intensity augmentation adds Gaussian noise within scanner-plausible ranges (PET
noise proportional to uptake, CT noise in HU) and a PET calibration jitter that is shared by
all regions of one visit. Unobserved visit-regions and padded lesion slots stay exactly
zero, and visit order and survival targets are never modified.

Axis convention of the crops: ``[D, H, W] = [z (cranio-caudal), y (antero-posterior),
x (left-right)]``.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F

from ..models.batch import LESION_REGION, region_key

logger = logging.getLogger("lmdsurv.train.augment")

#: Array axis of the left-right direction (never flipped).
LR_AXIS = 2


@dataclass
class AugmentConfig:
    """Augmentation settings (the ``train.augment`` section of a run configuration)."""

    enabled: bool = True
    p_spatial: float = 0.8
    max_rotation_deg: float = 10.0
    max_translation_vox: float = 4.0
    flip_prob: float = 0.0
    flip_axes: tuple[int, ...] = ()
    p_noise: float = 0.5
    pet_noise_rel: float = 0.05
    ct_noise_hu: float = 15.0
    pet_jitter: float = 0.05

    def __post_init__(self) -> None:
        self.flip_axes = tuple(int(a) for a in self.flip_axes)
        if LR_AXIS in self.flip_axes:
            raise ValueError("flipping the left-right axis would change laterality and is not allowed")
        if any(a not in (0, 1) for a in self.flip_axes):
            raise ValueError("flip_axes may only contain 0 (cranio-caudal) and 1 (antero-posterior)")
        for name in ("p_spatial", "flip_prob", "p_noise"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        if not 0.0 <= self.pet_jitter < 0.5:
            raise ValueError("pet_jitter must be in [0, 0.5)")

    @classmethod
    def from_mapping(cls, mapping: Mapping | None) -> "AugmentConfig":
        mapping = dict(mapping or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - names)
        if unknown:
            logger.warning("AugmentConfig: ignoring unknown settings %s", unknown)
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in mapping.items() if k in names})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flip_axes"] = list(self.flip_axes)
        return d


def _rotation_matrices(angles: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [M, 3, 3] from angles [M, 3] (radians) about the x, y and z axes."""
    cx, cy, cz = torch.cos(angles).unbind(-1)
    sx, sy, sz = torch.sin(angles).unbind(-1)
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).view(-1, 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).view(-1, 3, 3)
    return rz @ ry @ rx


def random_affine(n: int, shape: Sequence[int], cfg: AugmentConfig, device: torch.device,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Random rigid transforms as ``affine_grid`` matrices [n, 3, 4] for crops of ``shape`` (D, H, W).

    Rotations and translations are drawn in voxel units and converted to the normalised
    coordinates of :func:`torch.nn.functional.affine_grid` (coordinate order x, y, z).
    """
    def u(*s: int) -> torch.Tensor:
        return torch.rand(*s, generator=generator, device=device) * 2.0 - 1.0

    d, h, w = (float(x) for x in shape)
    half = torch.tensor([w, h, d], device=device) / 2.0               # voxel half-extent (x, y, z)
    angles = u(n, 3) * math.radians(cfg.max_rotation_deg)
    rot = _rotation_matrices(angles)
    flips = torch.ones(n, 3, device=device)
    if cfg.flip_prob > 0 and cfg.flip_axes:
        for axis in cfg.flip_axes:                                    # array axis 0 -> z, 1 -> y
            coord = 2 - axis
            flip = torch.rand(n, generator=generator, device=device) < cfg.flip_prob
            flips[flip, coord] = -1.0
    rot = rot * flips.unsqueeze(1)
    active = torch.rand(n, generator=generator, device=device) < cfg.p_spatial
    eye = torch.eye(3, device=device).expand(n, 3, 3)
    rot = torch.where(active.view(n, 1, 1), rot, eye)
    shift_vox = u(n, 3) * cfg.max_translation_vox * active.unsqueeze(-1)
    # voxel-space map p_in = R p_out + s  ->  normalised: n_in = S^-1 R S n_out + S^-1 s
    theta_rot = rot * half.view(1, 1, 3) / half.view(1, 3, 1)         # S^-1 R S
    theta_t = shift_vox / half
    return torch.cat([theta_rot, theta_t.unsqueeze(-1)], dim=-1)


class GPUAugmenter:
    """Applies :class:`AugmentConfig` augmentations to a batch already on the device.

    Args:
        config: augmentation settings.
        ct_scale_hu: HU per unit of the z-normalised CT, per region (the CT standard
            deviation of the region's window); converts the HU noise level to model units.
        seed: seed of the augmentation random stream.
    """

    def __init__(self, config: AugmentConfig | Mapping | None = None,
                 ct_scale_hu: Mapping[str, float] | None = None, seed: int = 0) -> None:
        self.cfg = config if isinstance(config, AugmentConfig) else AugmentConfig.from_mapping(config)
        self.ct_scale_hu = dict(ct_scale_hu or {})
        self.seed = int(seed)
        self._generators: dict[str, torch.Generator] = {}

    def _gen(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            self._generators[key] = g
        return self._generators[key]

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: g.get_state() for k, g in self._generators.items()}

    def load_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        for key, s in state.items():
            g = self._gen(torch.device(key))
            g.set_state(s)

    @torch.no_grad()
    def __call__(self, batch: Mapping[str, torch.Tensor], regions: Sequence[str]) -> dict[str, torch.Tensor]:
        """Return an augmented shallow copy of ``batch`` (image entries of ``regions`` replaced)."""
        out = dict(batch)
        if not self.cfg.enabled:
            return out
        first = batch[region_key(regions[0], "pet")]
        device = first.device
        gen = self._gen(device)
        b, v = batch[region_key(regions[0], "observed")].shape
        jitter = 1.0 + (torch.rand(b, v, generator=gen, device=device) * 2.0 - 1.0) * self.cfg.pet_jitter
        for region in regions:
            pet = batch[region_key(region, "pet")]
            ct = batch[region_key(region, "ct")]
            mask = batch[region_key(region, "mask")]
            if region == LESION_REGION:
                valid = batch[region_key(region, "instance_valid")].bool() \
                    & batch[region_key(region, "observed")].bool().unsqueeze(-1)
                lead = valid.shape                                     # [B, V, N]
                row_jitter = jitter.unsqueeze(-1).expand(lead)
            else:
                valid = batch[region_key(region, "observed")].bool()
                lead = valid.shape                                     # [B, V]
                row_jitter = jitter
            sel = valid.reshape(-1)
            if not bool(sel.any()):
                continue
            spatial = pet.shape[len(lead) + 1:]
            c_pet, c_ct = pet.shape[len(lead)], ct.shape[len(lead)]
            rows_pet = pet.reshape(-1, c_pet, *spatial)[sel].float()
            rows_ct = ct.reshape(-1, c_ct, *spatial)[sel].float()
            rows_mask = mask.reshape(-1, mask.shape[len(lead)], *spatial)[sel].float()
            m = rows_pet.shape[0]
            theta = random_affine(m, spatial, self.cfg, device, gen)
            grid = F.affine_grid(theta, [m, 1, *spatial], align_corners=False)
            images = torch.cat([rows_pet, rows_ct], dim=1)
            # Background outside the field of view: zero SUV, and the CT value of the crop corner.
            ct_fill = rows_ct[:, :, :1, :1, :1]
            images[:, c_pet:] = images[:, c_pet:] - ct_fill
            warped = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            warped[:, c_pet:] = warped[:, c_pet:] + ct_fill
            new_mask = F.grid_sample(rows_mask, grid, mode="nearest", padding_mode="zeros", align_corners=False)
            new_pet, new_ct = warped[:, :c_pet], warped[:, c_pet:]
            # PET calibration jitter (shared per visit) and uptake-proportional noise.
            new_pet = new_pet * row_jitter.reshape(-1)[sel].view(m, 1, 1, 1, 1)
            noisy = torch.rand(m, generator=gen, device=device) < self.cfg.p_noise
            if bool(noisy.any()):
                level = torch.rand(m, generator=gen, device=device) * noisy
                pet_sd = (self.cfg.pet_noise_rel * level).view(m, 1, 1, 1, 1)
                eps = torch.randn(new_pet.shape, generator=gen, device=device)
                new_pet = new_pet + eps * pet_sd * new_pet.clamp_min(0.0)
                ct_unit = self.ct_scale_hu.get(region, 0.0)
                if ct_unit > 0 and self.cfg.ct_noise_hu > 0:
                    ct_sd = (self.cfg.ct_noise_hu / ct_unit * level).view(m, 1, 1, 1, 1)
                    new_ct = new_ct + torch.randn(new_ct.shape, generator=gen, device=device) * ct_sd
            new_pet = new_pet.clamp_min(0.0)
            out[region_key(region, "pet")] = _scatter_rows(pet, sel, new_pet)
            out[region_key(region, "ct")] = _scatter_rows(ct, sel, new_ct)
            out[region_key(region, "mask")] = _scatter_rows(mask, sel, new_mask)
        return out


def _scatter_rows(original: torch.Tensor, sel: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Copy of ``original`` with the selected flattened rows replaced (others unchanged)."""
    flat = original.reshape(-1, *original.shape[-4:]).clone()
    flat[sel] = rows.to(flat.dtype)
    return flat.view(original.shape)


__all__ = ["AugmentConfig", "GPUAugmenter", "LR_AXIS", "random_affine"]
