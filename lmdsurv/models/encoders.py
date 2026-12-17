"""Three-dimensional residual encoders, masked pooling, and attention pooling."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm with the largest group count ``<= max_groups`` dividing ``channels``."""
    groups = max(1, min(max_groups, channels))
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualBlock3d(nn.Module):
    """Basic residual block: conv-GN-SiLU-conv-GN plus (projected) shortcut, then SiLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 max_groups: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = group_norm(out_channels, max_groups)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = group_norm(out_channels, max_groups)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
                group_norm(out_channels, max_groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.shortcut(x))


def masked_global_average_pool(features: torch.Tensor, mask: torch.Tensor | None,
                               eps: float = 1e-6) -> torch.Tensor:
    """Average ``features`` [N, C, d, h, w] over voxels weighted by ``mask`` [N, 1, D, H, W].

    The mask is area-averaged to the feature resolution, so partially covered feature
    voxels receive fractional weight. Rows whose mask is empty fall back to the plain
    global average over the crop.
    """
    plain = features.mean(dim=(2, 3, 4))
    if mask is None:
        return plain
    weight = F.adaptive_avg_pool3d(mask.to(features.dtype), features.shape[2:])
    total = weight.sum(dim=(2, 3, 4))
    pooled = (features * weight).sum(dim=(2, 3, 4)) / total.clamp_min(eps)
    return torch.where(total > eps, pooled, plain)


class ResidualEncoder3d(nn.Module):
    """3-D residual convolutional encoder with GroupNorm and masked global average pooling.

    A strided stem halves the resolution, then one stage per entry of ``widths`` follows
    (the first stage keeps resolution, later stages downsample by two). Each stage has
    ``depths[i]`` residual blocks. The output is a ``widths[-1]``-dimensional embedding
    obtained by masked global average pooling of the last feature map.

    Args:
        in_channels: number of image channels (the mask is appended when
            ``mask_as_input`` is true).
        widths: channel width of each stage.
        depths: residual blocks per stage (default one per stage).
        mask_as_input: concatenate the mask as an extra input channel.
        dropout: channel dropout inside residual blocks.
        gradient_checkpointing: recompute stage activations in backward to save memory.
    """

    def __init__(self, in_channels: int = 1, widths: Sequence[int] = (16, 32, 64, 128),
                 depths: Sequence[int] | None = None, mask_as_input: bool = True,
                 dropout: float = 0.0, max_groups: int = 8,
                 gradient_checkpointing: bool = False) -> None:
        super().__init__()
        widths = tuple(int(w) for w in widths)
        depths = tuple(int(d) for d in (depths or (1,) * len(widths)))
        if len(depths) != len(widths) or not widths:
            raise ValueError("widths and depths must be non-empty and of equal length")
        self.mask_as_input = mask_as_input
        self.gradient_checkpointing = gradient_checkpointing
        stem_in = in_channels + (1 if mask_as_input else 0)
        self.stem = nn.Sequential(
            nn.Conv3d(stem_in, widths[0], 3, stride=2, padding=1, bias=False),
            group_norm(widths[0], max_groups),
            nn.SiLU(inplace=True),
        )
        stages = []
        prev = widths[0]
        for i, (width, depth) in enumerate(zip(widths, depths)):
            blocks = [ResidualBlock3d(prev, width, stride=1 if i == 0 else 2,
                                      max_groups=max_groups, dropout=dropout)]
            blocks += [ResidualBlock3d(width, width, max_groups=max_groups, dropout=dropout)
                       for _ in range(depth - 1)]
            stages.append(nn.Sequential(*blocks))
            prev = width
        self.stages = nn.ModuleList(stages)
        self.out_dim = widths[-1]
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        # Zero-initialise the last norm of each residual branch so blocks start near identity.
        for m in self.modules():
            if isinstance(m, ResidualBlock3d):
                nn.init.zeros_(m.norm2.weight)

    def feature_map(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Last-stage feature map for ``image`` [N, C, D, H, W]."""
        x = image
        if self.mask_as_input:
            if mask is None:
                mask = torch.ones_like(image[:, :1])
            x = torch.cat([image, mask.to(image.dtype)], dim=1)
        x = self.stem(x)
        for stage in self.stages:
            if self.gradient_checkpointing and self.training and x.requires_grad:
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
        return x

    def forward(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Embedding [N, out_dim] of ``image`` [N, C, D, H, W] pooled within ``mask``."""
        return masked_global_average_pool(self.feature_map(image, mask), mask)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax of ``logits`` restricted to ``mask``; fully masked slices return zeros.

    Computed in float32 for numerical stability under mixed precision.
    """
    logits = logits.float().masked_fill(~mask, float("-inf"))
    any_valid = mask.any(dim=dim, keepdim=True)
    logits = torch.where(any_valid, logits, torch.zeros_like(logits))
    weights = torch.softmax(logits, dim=dim)
    return weights * mask.to(weights.dtype)


class AttentionPooling(nn.Module):
    """Permutation-invariant attention pooling over a set dimension.

    ``alpha_n = softmax_n(w^T tanh(W x_n))`` over valid elements and the pooled output is
    ``sum_n alpha_n * V x_n`` (``V`` is the identity unless ``out_dim`` is given).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int | None = None) -> None:
        super().__init__()
        self.score_hidden = nn.Linear(in_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        self.value: nn.Module = nn.Linear(in_dim, out_dim) if out_dim is not None else nn.Identity()
        self.out_dim = out_dim if out_dim is not None else in_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``x`` [..., N, F] over valid ``mask`` [..., N]; return (pooled, weights)."""
        logits = self.score(torch.tanh(self.score_hidden(x))).squeeze(-1)
        weights = masked_softmax(logits, mask, dim=-1)
        values = self.value(x)
        pooled = (weights.unsqueeze(-1).to(values.dtype) * values).sum(dim=-2)
        return pooled, weights


class MeanPooling(nn.Module):
    """Masked mean over a set dimension (ablation counterpart of :class:`AttentionPooling`)."""

    def __init__(self, in_dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        self.value: nn.Module = nn.Linear(in_dim, out_dim) if out_dim is not None else nn.Identity()
        self.out_dim = out_dim if out_dim is not None else in_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        values = self.value(x)
        pooled = (weights.unsqueeze(-1).to(values.dtype) * values).sum(dim=-2)
        return pooled, weights
