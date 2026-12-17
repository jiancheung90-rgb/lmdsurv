"""Survival-analysis utilities: metrics, bootstrap inference, folds and discrete-time tools.

Public names are re-exported lazily from the submodules so that importing a single
submodule (or running ``python -m lmdsurv.survival.splits``) does not load the others.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, ...]] = {
    "bootstrap": (
        "BootstrapResult", "PairedBootstrapResult", "align_prediction_tables", "bootstrap_indices",
        "bootstrap_metric", "paired_bootstrap",
    ),
    "discrete": (
        "cox_ph_loss", "cox_ph_loss_torch", "discrete_nll", "discrete_nll_torch", "discretize",
        "hazards_from_logits", "interpolate_survival", "ipcw_training_weights", "make_interval_grid",
        "survival_from_hazards", "survival_from_logits",
    ),
    "metrics": (
        "CalibrationResult", "CensoringKM", "ConcordanceResult", "KaplanMeier", "brier_score",
        "calibration_slope", "concordance", "cumulative_dynamic_auc", "harrell_cindex",
        "integrated_brier_score", "kaplan_meier", "uno_cindex",
    ),
    "splits": (
        "DEVELOPMENT", "FINAL", "HONEST_BROKER", "Splits", "SplitsMismatchError", "load_splits",
        "make_or_load_splits", "make_splits",
    ),
}
_LOOKUP = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_LOOKUP)


def __getattr__(name: str) -> Any:
    module = _LOOKUP.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
