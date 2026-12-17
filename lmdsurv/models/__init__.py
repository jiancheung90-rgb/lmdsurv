"""Public interface to LMD-Surv and its survival objectives."""
from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files

import yaml

from .batch import Batch, batch_to_device, collate_samples, make_synthetic_batch, region_key, validate_batch
from .heads import risk_from_outputs, survival_from_outputs
from .lmdsurv import LMDSurv, LMDSurvConfig, count_parameters
from .losses import LossConfig, LossOutput, compute_objective

MODEL_NAMES = ("lmdsurv",)


def build_study_model() -> LMDSurv:
    """Build a randomly initialised LMD-Surv with the full study configuration."""
    preset = files("lmdsurv").joinpath("configs", "lmdsurv.yaml")
    settings = yaml.safe_load(preset.read_text(encoding="utf-8"))
    return build_model(settings["model"], settings["model_config"])


def build_model(name: str = "lmdsurv", config: Mapping | LMDSurvConfig | None = None) -> LMDSurv:
    """Construct LMD-Surv from architecture settings or a resolved configuration."""
    if name.lower() != "lmdsurv":
        raise KeyError(f"unknown model {name!r}, expected 'lmdsurv'")
    if isinstance(config, Mapping) and "model_config" in config:
        raise ValueError("Pass config['model_config'] to build_model, not the entire training configuration.")
    return LMDSurv(config if isinstance(config, LMDSurvConfig) else LMDSurvConfig.from_mapping(config))


__all__ = [
    "Batch", "LMDSurv", "LMDSurvConfig", "LossConfig", "LossOutput", "MODEL_NAMES",
    "batch_to_device", "build_model", "build_study_model", "collate_samples", "compute_objective", "count_parameters",
    "make_synthetic_batch", "region_key", "risk_from_outputs", "survival_from_outputs", "validate_batch",
]
