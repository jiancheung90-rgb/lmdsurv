"""Command-line entry point: train and evaluate one model configuration on one or more folds.

Usage::

    python -m lmdsurv.train.run_experiment --experiment bench \\
        --fold 3 --seed 0 --gpu 0 [--override train.lr=1e-4 --override data.cache=false] [--force]

    --fold k       outer fold k (train on its inner-training split, early stopping on inner fold
                   ``data.inner_val_fold``, predict the held-out outer fold); run id ``..._f<kk>_s<seed>``,
                   or ``..._f<kk>_v<j>_s<seed>`` when ``data.inner_val_fold = j > 0``
    --fold f03_v2  outer fold 3 with inner validation fold 2 (``..._f03_v2_s<seed>``)
    --fold hb      honest-broker mode: train on the development partition (inner validation split)
                   and predict the honest-broker partition once
    --fold inner2  train on the development partition minus 'final' inner fold 2, early stopping on
                   it, predict inner fold 2 and the honest-broker partition (``..._inner2_s<seed>``)
    --fold all     every outer fold in sequence; ``inner`` = every ``inner<k>``; ranges such as
                   ``0..4`` or ``inner0..inner4`` and comma lists are accepted
    --val-folds 0-4  expand every outer fold k into ``f<kk>_v<j>`` for the listed inner folds j

Use --dry-run to check the configuration and run identifiers without data.
Finished runs are skipped. Interrupted runs resume from their last completed
epoch. Use --force to move a previous run to a backup and start over.
"""
from __future__ import annotations

import argparse
import copy
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

from ..config import Paths
from .trainer import deep_merge, normalise_fold, resolve_config, run_id_for_config, train_fold

logger = logging.getLogger("lmdsurv.train.run_experiment")

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


# --------------------------------------------------------------------------- configuration files
def load_config(path: Path | str) -> dict[str, Any]:
    """Load a YAML run configuration, resolving a chain of ``base`` files (relative paths)."""
    path = Path(path).resolve()
    seen: set[Path] = set()

    def load(p: Path) -> dict[str, Any]:
        if p in seen:
            raise ValueError(f"circular 'base' reference involving {p}")
        seen.add(p)
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"{p} does not contain a mapping")
        base = cfg.pop("base", None)
        if base:
            return deep_merge(load((p.parent / base).resolve()), cfg)
        return cfg

    return load(path)


def parse_override(text: str) -> tuple[list[str], Any]:
    """``a.b.c=value`` -> (``["a", "b", "c"]``, YAML-parsed value)."""
    if "=" not in text:
        raise ValueError(f"override {text!r} is not of the form key=value")
    key, value = text.split("=", 1)
    keys = [k for k in key.strip().split(".") if k]
    if not keys:
        raise ValueError(f"override {text!r} has an empty key")
    return keys, _coerce_number(yaml.safe_load(value))


def _coerce_number(value: Any) -> Any:
    """Convert numeric strings that YAML 1.1 leaves as text (``1e-4``) to numbers."""
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        return float(value)
    if isinstance(value, list):
        return [_coerce_number(v) for v in value]
    return value


def apply_overrides(cfg: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``key=value`` overrides (dotted keys create nested sections as needed)."""
    out = copy.deepcopy(dict(cfg))
    for text in overrides:
        keys, value = parse_override(text)
        node = out
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value
    return out


def prepare_config(path: Path | str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Load, override and resolve a configuration file."""
    return resolve_config(apply_overrides(load_config(path), overrides))


# --------------------------------------------------------------------------- fold lists
def parse_int_list(text: str) -> list[int]:
    """``"0"``, ``"0,3,5"``, ``"0-4"`` or ``"0..4"`` (inclusive ranges may be mixed with commas)."""
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        sep = ".." if ".." in part else ("-" if "-" in part[1:] else None)
        if sep:
            lo, hi = (int(x) for x in part.split(sep, 1))
            if hi < lo:
                raise ValueError(f"empty range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("no integers given")
    return out


def _expand_range(token: str) -> list[str]:
    """``"inner0..inner4"`` / ``"0..9"`` / ``"f00_v0..f00_v4"`` -> the individual tokens."""
    a, b = (s.strip() for s in token.split("..", 1))
    ma, mb = re.fullmatch(r"(.*?)(\d+)", a), re.fullmatch(r"(.*?)(\d+)", b)
    if not ma or not mb or ma.group(1) != mb.group(1):
        raise ValueError(f"range {token!r} must look like 'inner0..inner4' or '0..9'")
    lo, hi = int(ma.group(2)), int(mb.group(2))
    if hi < lo:
        raise ValueError(f"empty range {token!r}")
    width = len(ma.group(2)) if ma.group(2).startswith("0") and len(ma.group(2)) > 1 else 0
    return [f"{ma.group(1)}{i:0{width}d}" for i in range(lo, hi + 1)]


def expand_folds(text: str | Sequence[int | str], n_outer: int, n_inner: int,
                 val_folds: Sequence[int] | None = None) -> list[int | str]:
    """Fold specifications from a comma list (duplicates removed, order kept).

    Tokens: ``all`` (outer folds ``0 .. n_outer - 1``), ``hb``, ``inner`` (``inner0 ..
    inner<n_inner - 1>``), single specifications (``3``, ``f03_v2``, ``inner2``) and ranges
    (``0..4``, ``inner0..inner4``). With ``val_folds``, every outer fold without an explicit
    ``_v<j>`` becomes ``f<kk>_v<j>`` for each listed ``j``.
    """
    tokens = [str(t) for t in text] if not isinstance(text, str) else text.split(",")
    folds: list[int | str] = []
    for token in tokens:
        token = token.strip().lower()
        if not token:
            continue
        if token == "all":
            folds.extend(range(n_outer))
        elif token in ("inner", "inner_all", "all_inner"):
            folds.extend(f"inner{k}" for k in range(n_inner))
        elif ".." in token:
            folds.extend(normalise_fold(t) for t in _expand_range(token))
        else:
            folds.append(normalise_fold(token))
    if val_folds is not None:
        expanded: list[int | str] = []
        for f in folds:
            if isinstance(f, int):
                expanded.extend(f"f{f:02d}_v{int(j)}" for j in val_folds)
            else:
                expanded.append(f)
        folds = expanded
    out: list[int | str] = []
    for f in folds:
        if f not in out:
            out.append(f)
    if not out:
        raise ValueError("Specify at least one fold")
    return out


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train and evaluate LMD-Surv on one or more folds.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "lmdsurv.yaml", help="run configuration (YAML)")
    ap.add_argument("--experiment", default="bench", help="experiment label used in run identifiers")
    ap.add_argument("--fold", default="0",
                    help="fold specifications: outer index, 'f<kk>_v<j>', 'hb', 'inner<k>', 'inner', 'all', "
                         "ranges ('0..4') and comma lists")
    ap.add_argument("--val-folds", default=None,
                    help="inner validation folds for every outer fold ('0-4'): runs f<kk>_v<j>")
    ap.add_argument("--seed", type=int, default=None, help="training seed (default: config seed)")
    device = ap.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, default=None, help="CUDA device index (default: CPU if no GPU, else 0)")
    device.add_argument("--cpu", action="store_true", help="train on the CPU")
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="configuration override with a dotted key (repeatable)")
    ap.add_argument("--force", action="store_true", help="back up an existing run and retrain")
    ap.add_argument("--dry-run", action="store_true", help="show the configuration, paths and run identifiers without training")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = prepare_config(args.config, args.override)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    folds = expand_folds(args.fold, int(cfg["data"]["n_outer"]), int(cfg["data"]["n_inner"]),
                         parse_int_list(args.val_folds) if args.val_folds else None)
    if args.cpu or (args.gpu is None and not torch.cuda.is_available()):
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu if args.gpu is not None else 0}")
    run_ids = [run_id_for_config(args.experiment, cfg, f)[0] for f in folds]
    if args.dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False))
        paths = Paths()
        print("splits:", cfg["data"].get("splits_path") or paths.derived / "splits.json")
        print("outputs:", paths.runs)
        print("logs:", paths.logs)
        print("runs:", " ".join(run_ids))
        return 0
    paths = Paths().ensure()
    failures = 0
    for fold, run_id in zip(folds, run_ids):
        try:
            meta = train_fold(cfg, fold, cfg["seed"], device, experiment=args.experiment, paths=paths,
                              force=args.force, run_id=run_id)
            test = meta.get("test") or {}
            logger.info("%s: state %s, test C %s, IBS %s", run_id, meta.get("state"), test.get("cindex"),
                        test.get("ibs"))
        except Exception:  # noqa: BLE001 - continue with the remaining folds, report at exit
            failures += 1
            logger.exception("run %s failed", run_id)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
