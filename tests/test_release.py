"""Release-level checks using synthetic inputs only."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from lmdsurv import __main__ as cli
from lmdsurv.models import build_study_model, count_parameters
from lmdsurv.survival.splits import load_splits


def test_study_configuration_and_smoke(capsys):
    model = build_study_model()
    assert count_parameters(model) == 2_353_266
    assert model.baseline_aux_head is not None
    assert model.config.biomarker_skip and model.config.biomarker_skip_clinical
    assert len(model.config.regions) == 7
    assert (model.config.n_intervals, model.config.n_clinical, model.config.aux_dim) == (12, 14, 9)
    assert cli.main(["smoke"]) == 0
    assert "2,353,266" in capsys.readouterr().out


def test_plan_only_writes_to_stdout(tmp_path, capsys):
    root = tmp_path / "new workspace"
    assert cli.main(["preprocess", "--workspace", str(root), "--no-qc",
                     "--gpus", "0,1", "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert not root.exists()
    assert plan.count(" -m lmdsurv.") == len(cli.STAGES)
    assert "--mode fast --gpus 0,1" in plan
    assert "--no-qc" in plan
    assert "--filter-column primary_cohort --event-column residual_event" in plan
    assert "--seed 2024 --n-outer 10 --n-inner 5" in plan
    assert [plan.index(f"[{stage}]") for stage in cli.STAGES] == sorted(
        plan.index(f"[{stage}]") for stage in cli.STAGES
    )


@pytest.mark.parametrize("extra", [
    ["--workers", "0"], ["--threads", "-1"], ["--gpus", ""],
    ["--from-stage", "segment", "--through-stage", "convert"],
])
def test_invalid_options(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        cli.main(["preprocess", "--workspace", str(tmp_path), "--dry-run", *extra])
    assert exc.value.code == 2


def test_missing_inputs_do_not_start_pipeline(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["preprocess", "--workspace", str(tmp_path)])
    error = capsys.readouterr().err
    assert "data_dictionary.txt" in error and "lmdsurv-ingest" in error
    assert not list(tmp_path.iterdir())


def test_failure_stops_later_stages(tmp_path, monkeypatch):
    calls = []
    before = os.environ.get("LMDSURV_WORKSPACE")

    def execute(command, *, env, check):
        assert env["LMDSURV_WORKSPACE"] == str(tmp_path.resolve())
        calls.append(command[2])
        return SimpleNamespace(returncode=9 if len(calls) == 2 else 0)

    monkeypatch.setattr(cli.subprocess, "run", execute)
    assert cli.main(["preprocess", "--workspace", str(tmp_path), "--from-stage", "convert"]) == 9
    assert calls == ["lmdsurv.data.convert", "lmdsurv.data.segmentation"]
    assert os.environ.get("LMDSURV_WORKSPACE") == before


def test_split_stage_filters_before_splitting(tmp_path: Path):
    derived = tmp_path / "data" / "derived"
    derived.mkdir(parents=True)
    cohort = pd.DataFrame({
        "patient_id": [f"synthetic-{i}" for i in range(54)],
        "primary_cohort": [True] * 52 + [False] * 2,
        "partition": ["sample"] * 40 + ["honest_broker"] * 14,
        "residual_event": [1, 0] * 27,
    })
    cohort.to_parquet(derived / "cohort.parquet", index=False)
    assert cli.main(["preprocess", "--workspace", str(tmp_path), "--from-stage", "splits"]) == 0
    splits = load_splits(derived / "splits.json")
    assert len(splits.development) == 40
    assert len(splits.honest_broker) == 12
    assert not set(splits.development) & set(splits.honest_broker)
