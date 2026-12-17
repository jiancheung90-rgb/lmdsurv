"""Command-line entry point for the LMD-Surv study configuration and preprocessing."""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULT_SEED, N_INNER_FOLDS, N_OUTER_FOLDS, Paths

STAGES = (
    "clinical", "audit", "convert", "segment", "crops", "biomarkers",
    "organs", "longitudinal", "cohort", "splits",
)


def smoke() -> None:
    """Run the study architecture on synthetic paired visits without reading any patient files."""
    import torch

    from .models import build_study_model, count_parameters, make_synthetic_batch

    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(0)
    model = build_study_model().cpu().eval()
    cfg = model.config
    batch = make_synthetic_batch(2, aux_dim=cfg.aux_dim, q_dim=cfg.q_dim, n_intervals=cfg.n_intervals)
    with torch.inference_mode():
        outputs = model(batch)
    expected = {
        "survival": (2, cfg.n_intervals),
        "risk": (2,),
        "aux": (2, cfg.aux_dim),
        "baseline_hazard_logits": (2, cfg.n_intervals),
        "region_attention": (2, len(cfg.regions)),
    }
    for key, shape in expected.items():
        if outputs[key].shape != shape or not torch.isfinite(outputs[key]).all():
            raise RuntimeError(f"Invalid output for {key}. Expected finite values with shape {shape}.")
    surv = outputs["survival"]
    if ((surv < 0) | (surv > 1)).any() or (surv.diff(dim=1) > 1e-6).any():
        raise RuntimeError("Survival probabilities must be non-increasing and lie in [0, 1].")
    print(f"LMD-Surv {__version__} passed the CPU smoke test with {count_parameters(model):,} trainable parameters.")
    print(f"Two synthetic patients with paired visits, {len(cfg.regions)} regions, "
          f"{cfg.n_intervals} survival intervals and {cfg.aux_dim} auxiliary targets.")


def commands(args: argparse.Namespace, paths: Paths) -> dict[str, list[str]]:
    """Build the study pipeline. Each stage runs in its own process."""
    workers = ["--workers", str(args.workers)]
    threads = ["--threads", str(args.threads)]
    return {
        "clinical": ["data.clinical"],
        "audit": ["data.dicom_audit", *workers],
        "convert": ["data.convert", *workers],
        "segment": [
            "data.segmentation", "run", "--mode", "fast", "--gpus", args.gpus,
            "--per-gpu", "1", *threads, *workers, *(["--no-qc"] if args.no_qc else []),
        ],
        "crops": ["data.crops", *workers, *threads],
        "biomarkers": ["features.biomarkers", "--stage", "extract", *workers],
        "organs": ["features.organ_context", *workers],
        "longitudinal": ["features.biomarkers", "--stage", "longitudinal"],
        "cohort": ["data.cohort", "--require-post-ct"],
        "splits": [
            "survival.splits", "--cohort", str(paths.derived / "cohort.parquet"),
            "--filter-column", "primary_cohort", "--event-column", "residual_event",
            "--seed", str(DEFAULT_SEED), "--n-outer", str(N_OUTER_FOLDS),
            "--n-inner", str(N_INNER_FOLDS), "--out", str(paths.derived / "splits.json"),
        ],
    }


def check_inputs(paths: Paths, stages: list[str]) -> None:
    """Check raw inputs before starting any new work."""
    required = []
    if "clinical" in stages:
        required.extend([paths.data / "clinical" / "data_dictionary.txt",
                         paths.forms_sample / "A0.csv", paths.forms_honest_broker / "A0.csv"])
    if "audit" in stages:
        required.extend([paths.manifest_digest, paths.series_index])
    missing = [str(p.relative_to(paths.workspace)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing inputs under {paths.workspace}\n  " + "\n  ".join(missing)
            + "\nSupply the clinical forms, data dictionary and manifest. "
              "Use lmdsurv-ingest for the local DICOM collection."
        )


def preprocess(args: argparse.Namespace) -> int:
    paths = Paths(workspace=args.workspace.expanduser().resolve())
    env = dict(os.environ, LMDSURV_WORKSPACE=str(paths.workspace))
    plan = commands(args, paths)
    stages = list(plan)[STAGES.index(args.from_stage):STAGES.index(args.through_stage) + 1]
    if not stages:
        raise ValueError("--through-stage must follow or equal --from-stage.")
    print(f"Workspace {paths.workspace}", flush=True)
    if not args.dry_run:
        check_inputs(paths, stages)
    for stage in stages:
        module, *flags = plan[stage]
        command = [sys.executable, "-m", f"lmdsurv.{module}", *flags]
        print(f"[{stage}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            result = subprocess.run(command, env=env, check=False)
            if result.returncode:
                print(f"Stage '{stage}' failed. Resume with --from-stage {stage} after fixing the error.",
                      file=sys.stderr)
                return result.returncode
    return 0


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LMD-Surv | Longitudinal FDG PET/CT survival modelling for research use.",
        epilog="Use lmdsurv-ingest to import DICOM images, lmdsurv-train to fit a model "
               "and lmdsurv-ensemble to combine held-out predictions. Each command accepts --help.",
    )
    parser.add_argument("--version", action="version", version=f"LMD-Surv {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke", help="run a CPU check on synthetic data with random weights")
    prep = sub.add_parser("preprocess", help="prepare paired scans and event-stratified folds")
    prep.add_argument("--workspace", type=Path, default=Paths().workspace,
                      help="defaults to LMDSURV_WORKSPACE or ./workspace")
    prep.add_argument("--workers", type=positive, default=2, help="CPU worker processes")
    prep.add_argument("--threads", type=positive, default=2, help="threads per imaging worker")
    prep.add_argument("--gpus", default="0", help="comma-separated GPU indices for TotalSegmentator")
    prep.add_argument("--no-qc", action="store_true", help="skip generation of QC images")
    prep.add_argument("--from-stage", choices=STAGES, default=STAGES[0])
    prep.add_argument("--through-stage", choices=STAGES, default=STAGES[-1])
    prep.add_argument("--dry-run", action="store_true", help="print commands without accessing the workspace")
    args = parser.parse_args(argv)
    if args.command == "smoke":
        smoke()
        return 0
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpus):
        prep.error("Specify GPU indices such as 0 or 0,1.")
    try:
        return preprocess(args)
    except (ValueError, FileNotFoundError) as exc:
        prep.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
