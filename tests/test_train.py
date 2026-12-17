"""Tests for the landmark dataset, augmentation, training and experiment CLI.

All tests run on a small synthetic workspace (tiny crops, CPU training of two epochs).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from lmdsurv.config import CLINICAL_SLOTS, REGIONS, Paths
from lmdsurv.datasets import Q_DIM, DataConfig, LandmarkDataset, load_cohort, make_synthetic_workspace, prepare_batch
from lmdsurv.models import collate_samples, validate_batch
from lmdsurv.survival.splits import HONEST_BROKER, make_or_load_splits
from lmdsurv.train import trainer as trainer_mod
from lmdsurv.train.augment import AugmentConfig, GPUAugmenter
from lmdsurv.train.run_experiment import CONFIG_DIR, apply_overrides, load_config, main, prepare_config
from lmdsurv.train.trainer import (
    BreslowEstimator,
    EarlyStopping,
    config_hash,
    evaluation_grid,
    resolve_config,
    run_id_for,
    survival_metrics,
    train_fold,
)

BASE_CONFIG = CONFIG_DIR / "lmdsurv.yaml"
torch.set_num_threads(min(8, torch.get_num_threads()))

SMALL = [
    "train.min_best_epoch=0", "eval.log_test_curves=true",
    "data.organ_size=16", "data.lesion_size=12", "data.n_outer=4", "data.n_inner=3", "data.preload_threads=2",
    "train.epochs=2", "train.warmup_epochs=1", "train.min_epochs=1", "train.eval_batch_size=32",
    "model_config.encoder_widths=[8,16]", "model_config.encoder_depths=[1,1]",
]
DATA_CFG = DataConfig(organ_size=16, lesion_size=12, n_outer=4, n_inner=3, preload_threads=2)
#: Baseline-eligible development patients outside the primary cohort in the synthetic workspaces: the
#: packaged configuration trains with the pretreatment auxiliary loader (``data.baseline_aux``).
N_NON_PRIMARY = 6


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return make_synthetic_workspace(tmp_path_factory.mktemp("ws"), n_development=40, n_honest_broker=12,
                                    organ_size=16, lesion_size=12, seed=0, n_non_primary=N_NON_PRIMARY)


@pytest.fixture(scope="module")
def fold0(workspace: Paths) -> dict:
    cohort = load_cohort(workspace, DATA_CFG)
    splits = make_or_load_splits(cohort, path=workspace.derived / "splits.json", n_outer=4, n_inner=3)
    train = LandmarkDataset(cohort, splits, 0, "train", DATA_CFG, paths=workspace)
    val = LandmarkDataset(cohort, splits, 0, "val", DATA_CFG, stats=train.stats, store=train.store, paths=workspace)
    test = LandmarkDataset(cohort, splits, 0, "test", DATA_CFG, stats=train.stats, store=train.store,
                           paths=workspace)
    return {"cohort": cohort, "splits": splits, "train": train, "val": val, "test": test}


# ------------------------------------------------------------------------------- data
def test_synthetic_workspace_never_overwrites_data(tmp_path: Path) -> None:
    protected = tmp_path / "data" / "derived" / "clinical.parquet"
    protected.parent.mkdir(parents=True)
    protected.write_bytes(b"original")
    with pytest.raises(FileExistsError, match="new or empty workspace"):
        make_synthetic_workspace(tmp_path)
    assert protected.read_bytes() == b"original"


def test_cohort_fallback_matches_cohort_table(workspace: Paths) -> None:
    table = load_cohort(workspace, DATA_CFG)
    derived = load_cohort(workspace, DataConfig(cohort_path=str(workspace.derived / "absent.parquet")))
    assert set(table.columns) >= {"patient_id", "case", "partition", "time", "event", "entry", "dt"}
    merged = table.merge(derived, on="case", suffixes=("", "_d"))
    assert len(merged) == len(table) == 52
    np.testing.assert_allclose(merged["time"], merged["time_d"])
    np.testing.assert_array_equal(merged["event"], merged["event_d"])
    np.testing.assert_allclose(merged["entry"], merged["entry_d"])
    assert (table["partition"] == HONEST_BROKER).sum() == 12


def test_dataset_layout_and_observation_semantics(fold0: dict) -> None:
    train: LandmarkDataset = fold0["train"]
    batch = collate_samples([train[i] for i in range(len(train))])
    validate_batch(batch, require_targets=True)
    assert batch["lesion/pet"].dtype == torch.float16 and batch["tumour_burden/q"].shape[-1] == Q_DIM
    assert batch["clinical"].shape == (len(train), len(CLINICAL_SLOTS))
    assert batch["aux_target"].shape == (len(train), 9)
    assert int(batch["interval"].max()) < train.stats.n_intervals
    device_batch = prepare_batch(batch, "cpu")
    assert device_batch["thorax/ct"].dtype == torch.float32
    # unobserved visit-regions and padded lesion slots are exactly zero
    for region in REGIONS:
        obs = batch[f"{region}/observed"]
        pet = batch[f"{region}/pet"].float()
        if region == "lesion":
            valid = batch["lesion/instance_valid"]
            assert pet[~valid].abs().sum() == 0
            continue
        assert pet[~obs].abs().sum() == 0 and batch[f"{region}/q"][~obs].abs().sum() == 0
    # a post-treatment scan without residual lesion: lesion observed without instances,
    # tumour burden unobserved
    no_res = (~batch["lesion/instance_valid"][:, 1].any(-1)) & batch["lesion/observed"][:, 1]
    assert no_res.any()
    assert not batch["tumour_burden/observed"][no_res, 1].any()
    # heart crops are absent for some patients at both visits
    cases = np.asarray(train.cases)
    absent = torch.as_tensor((cases - 1) % 9 == 4)
    if absent.any():
        assert not batch["heart/observed"][absent].any()


def test_fold_statistics_come_from_training_patients(fold0: dict) -> None:
    train, val, test = fold0["train"], fold0["val"], fold0["test"]
    assert set(train.stats.train_ids) == set(train.patient_ids)
    assert not set(train.patient_ids) & set(val.patient_ids)
    assert not set(train.patient_ids) & set(test.patient_ids)
    assert val.stats is train.stats and test.stats is train.stats
    assert max(train.stats.cuts) == pytest.approx(train.time.max())
    # standardised clinical slots have mean ~0 over the training patients' observed values
    observed = ~train.clinical_missing
    for j in range(len(CLINICAL_SLOTS)):
        if observed[:, j].sum() > 2:
            assert abs(train.clinical[observed[:, j], j].mean()) < 1e-4
    assert np.all(train.clinical[train.clinical_missing] == 0)


# ------------------------------------------------------------------------------- augmentation
def test_augmentation_preserves_zeros_masks_and_laterality(fold0: dict) -> None:
    train = fold0["train"]
    batch = prepare_batch(collate_samples([train[i] for i in range(8)]), "cpu")
    regions = list(REGIONS)
    aug = GPUAugmenter({"p_spatial": 1.0, "p_noise": 1.0}, ct_scale_hu={r: 300.0 for r in regions}, seed=3)
    out = aug(batch, regions)
    for region in regions:
        for f in ("pet", "ct", "mask"):
            assert out[f"{region}/{f}"].shape == batch[f"{region}/{f}"].shape
        mask = out[f"{region}/mask"]
        assert torch.all((mask == 0) | (mask == 1))
        assert out[f"{region}/pet"].min() >= 0
        if region != "lesion":
            obs = batch[f"{region}/observed"]
            assert out[f"{region}/pet"][~obs].abs().sum() == 0
            assert not torch.equal(out[f"{region}/pet"][obs], batch[f"{region}/pet"][obs])
    for key in ("time", "event", "interval", "dt"):
        assert torch.equal(out[key], batch[key])
    same = GPUAugmenter({"p_spatial": 1.0, "p_noise": 1.0}, ct_scale_hu={r: 300.0 for r in regions}, seed=3)
    assert torch.equal(same(batch, regions)["thorax/pet"], out["thorax/pet"])
    identity = GPUAugmenter({"max_rotation_deg": 0.0, "max_translation_vox": 0.0, "p_noise": 0.0,
                             "pet_jitter": 0.0})(batch, regions)
    torch.testing.assert_close(identity["heart/pet"], batch["heart/pet"], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        AugmentConfig(flip_axes=(2,))


# ------------------------------------------------------------------------------- survival utilities
def test_breslow_survival_and_metrics() -> None:
    rng = np.random.default_rng(0)
    n = 80
    risk = rng.normal(size=n)
    entry = rng.uniform(100, 200, n)
    time = rng.exponential(400 * np.exp(-risk))
    event = rng.random(n) < 0.7
    br = BreslowEstimator.fit(risk, time, event, entry)
    grid = evaluation_grid(trainer_mod.DEFAULT_CONFIG["eval"])
    assert 365.25 in grid and 730.5 in grid
    surv = br.survival(risk, entry, grid)
    assert surv.shape == (n, grid.size) and np.all((surv >= 0) & (surv <= 1))
    assert np.all(np.diff(surv, axis=1) <= 1e-12)
    assert BreslowEstimator.from_dict(br.to_dict()).survival(risk[:3], entry[:3], grid).shape == (3, grid.size)
    m = survival_metrics(time, event, risk, surv, grid, time, event)
    assert set(m) >= {"cindex", "ibs", "auc_1y", "n", "events"}
    assert m["cindex"] > 0.6 and 0 < m["ibs"] < 0.3


def test_run_ids_and_configuration_tools(tmp_path: Path) -> None:
    assert run_id_for("bench", "lmdsurv", 3, 0) == "bench_lmdsurv_f03_s0"
    assert run_id_for("bench", "lmdsurv", "hb", 2) == "bench_lmdsurv_hb_s2"
    assert run_id_for("bench", "lmdsurv", "inner3", 0) == "bench_lmdsurv_inner3_s0"
    assert run_id_for("bench", "lmdsurv", "f03_v2", 0) == "bench_lmdsurv_f03_v2_s0"
    assert run_id_for("bench", "lmdsurv", 3, 0, inner_val_fold=0) == "bench_lmdsurv_f03_s0"
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"model": "lmdsurv", "train": {"lr": 1e-3, "epochs": 5}}))
    child = tmp_path / "child.yaml"
    child.write_text(yaml.safe_dump({"base": "base.yaml", "name": "x", "train": {"epochs": 7}}))
    cfg = load_config(child)
    assert cfg["train"] == {"lr": 1e-3, "epochs": 7} and "base" not in cfg
    cfg = apply_overrides(cfg, ["train.lr=3e-4", "model_config.regions=[lesion,thorax]", "data.cache=false"])
    assert cfg["train"]["lr"] == 3e-4 and cfg["model_config"]["regions"] == ["lesion", "thorax"]
    assert cfg["data"]["cache"] is False


def test_dry_run_without_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    workspace = tmp_path / "empty"
    monkeypatch.setenv("LMDSURV_WORKSPACE", str(workspace))
    assert main(["--fold", "all,inner", "--val-folds", "0-4", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "splits.json" in output and str(workspace / "runs") in output
    assert "logs:" in output and not workspace.exists()
    runs = output.rsplit("runs:", 1)[1].split()
    assert len(runs) == len(set(runs)) == 55
    assert "bench_lmdsurv_f09_v4_s0" in runs and "bench_lmdsurv_inner4_s0" in runs


def test_invalid_run_configuration_fails_before_training() -> None:
    with pytest.raises(ValueError, match="run identifiers"):
        run_id_for("../outside", "lmdsurv", 0, 0)
    with pytest.raises(ValueError, match="model_config"):
        prepare_config(BASE_CONFIG, ["model_config.unsupported_setting=1"])
    with pytest.raises(ValueError, match="at least one fold"):
        main(["--fold", ",", "--dry-run"])


def test_run_lock_is_exclusive_and_reusable(tmp_path: Path) -> None:
    path = tmp_path / ".run.lock"
    with trainer_mod._RunLock(path):
        with pytest.raises(RuntimeError, match="Cannot lock run"):
            with trainer_mod._RunLock(path):
                pytest.fail("simultaneous writes must be prevented")
    with trainer_mod._RunLock(path):
        assert path.is_file()


# ------------------------------------------------------------------------------- early stopping
def _select(stopper: EarlyStopping, records: list[dict]) -> tuple[int, int]:
    """(best epoch, last trained epoch) under the trainer's selection and stopping rule."""
    best, bad, last = None, 0, 0
    for r in records:
        if stopper.should_stop(r["epoch"], best, bad):
            break
        last = r["epoch"]
        if stopper.eligible(r["epoch"]):
            value = stopper.value(r)
            if stopper.improves(value, best):
                best, bad = {"epoch": r["epoch"], "value": value if math.isfinite(value) else None}, 0
            else:
                bad += 1
    assert best is not None
    return best["epoch"], last


def test_early_stopping_criteria() -> None:
    # epoch 1 mimics the baseline-hazard initialisation: good IBS without discrimination
    ibs = [0.180, 0.185, 0.183, 0.182, 0.184, 0.186]
    cindex = [0.50, 0.62, 0.70, 0.69, 0.71, 0.60]
    records = [{"epoch": e + 1, "val_ibs": i, "val_cindex": c, "val_loss": 1.0 - 0.01 * e}
               for e, (i, c) in enumerate(zip(ibs, cindex))]
    default = EarlyStopping.from_train_config(resolve_config({})["train"])
    assert default == EarlyStopping("val_ibs", 0.2, 0, 10, 25, 1e-4)
    assert default.to_dict() == {"monitor": "val_ibs", "mode": "min", "min_best_epoch": 0, "min_epochs": 10,
                                 "patience": 25, "min_delta": 1e-4}
    assert _select(default, records) == (1, 6)
    composite = EarlyStopping("val_composite", min_epochs=1)
    assert composite.value(records[2]) == pytest.approx(0.183 - 0.2 * (0.70 - 0.5))
    assert _select(composite, records) == (5, 6)
    assert _select(EarlyStopping("val_composite", composite_weight=0.0, min_epochs=1), records) == (1, 6)
    assert _select(EarlyStopping("val_cindex", min_epochs=1), records) == (5, 6)
    assert _select(EarlyStopping("val_loss", min_epochs=1), records) == (6, 6)
    assert _select(EarlyStopping("val_ibs", min_best_epoch=3, min_epochs=1), records) == (4, 6)
    # patience counts eligible epochs only; min_epochs delays stopping
    assert _select(EarlyStopping("val_ibs", min_epochs=1, patience=2), records) == (1, 3)
    assert _select(EarlyStopping("val_ibs", min_best_epoch=3, min_epochs=1, patience=2), records) == (4, 6)
    assert _select(EarlyStopping("val_ibs", min_epochs=5, patience=2), records) == (1, 5)
    # an undefined C-index makes the composite undefined; a finite value replaces a non-finite best
    assert math.isnan(composite.value({"val_ibs": 0.1, "val_cindex": float("nan")}))
    assert composite.improves(float("nan"), None) and composite.improves(0.3, {"value": None})
    assert not composite.improves(float("nan"), {"value": 0.3})
    assert EarlyStopping("val_composite", 0.3).to_dict()["composite_weight"] == 0.3


def test_early_stopping_settings_and_config_hash() -> None:
    lmd = prepare_config(BASE_CONFIG)
    assert lmd["train"]["monitor"] == "val_composite_auc"
    assert config_hash(prepare_config(BASE_CONFIG, ["train.monitor=val_composite_auc"])) == config_hash(lmd)
    assert config_hash(prepare_config(BASE_CONFIG, ["train.monitor=val_composite"])) != config_hash(lmd)
    with pytest.raises(ValueError, match=r"train\.monitor"):
        resolve_config({"train": {"monitor": "val_auc"}})
    with pytest.raises(ValueError, match="min_best_epoch"):
        resolve_config({"train": {"min_best_epoch": 500}})
    with pytest.raises(ValueError, match="composite_weight"):
        resolve_config({"train": {"monitor": "val_composite", "composite_weight": -1}})


def test_attention_regularisation_trains_and_logs_entropy(workspace: Paths) -> None:
    cfg = prepare_config(BASE_CONFIG, SMALL + ["model_config.region_dropout=0.3",
                                               "loss.lambda_attention_entropy=0.05",
                                               "name=lmdsurv_attention_diverse"])
    meta = train_fold(cfg, 2, 0, "cpu", experiment="t", paths=workspace)
    _check_run(workspace, "t_lmdsurv_attention_diverse_f02_s0")
    assert meta["model_config"]["region_dropout"] == 0.3
    records = [json.loads(line) for line in (workspace.runs / "t_lmdsurv_attention_diverse_f02_s0" /
                                             "metrics.jsonl").read_text().splitlines()]
    assert all(math.isfinite(r["train_attn_entropy"]) and r["train_attn_entropy"] >= -1e-6 for r in records)


# ------------------------------------------------------------------------------- training
def _check_run(workspace: Paths, run_id: str, fold_is_hb: bool = False) -> dict:
    run = workspace.runs / run_id
    for name in ("meta.json", "metrics.jsonl", "checkpoint.pt", "predictions.parquet", "config.yaml",
                 "val_predictions.parquet"):
        assert (run / name).exists(), name
    assert (workspace.logs / f"{run_id}.log").exists()
    assert not (run / "last.pt").exists()
    meta = json.loads((run / "meta.json").read_text())
    assert meta["state"] == "done" and meta["n_params"] > 0 and meta["best"]["epoch"] >= 1
    assert set(meta["test"]) >= {"cindex", "ibs", "auc_1y", "n", "events"}
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == list(range(1, len(records) + 1))
    keys = {"epoch", "train_loss", "val_loss", "val_cindex", "val_ibs", "val_auc_1y", "lr", "ts"}
    assert keys <= set(records[0])
    assert ("test_cindex" in records[0]) != fold_is_hb
    pred = pd.read_parquet(run / "predictions.parquet")
    assert {"patient_id", "partition", "fold", "time", "event", "risk", "surv_30", "surv_365.25",
            "surv_730.5"} <= set(pred.columns)
    surv = pred.filter(like="surv_").to_numpy()
    assert np.isfinite(surv).all() and (np.diff(surv, axis=1) <= 1e-6).all()
    assert (pred["fold"] == (-1 if fold_is_hb else meta["fold"])).all()
    return meta


def test_train_two_epochs_on_cpu(workspace: Paths) -> None:
    model = "lmdsurv"
    cfg = prepare_config(BASE_CONFIG, SMALL)
    meta = train_fold(cfg, 0, 0, "cpu", experiment="t", paths=workspace)
    checked = _check_run(workspace, f"t_{model}_f00_s0")
    assert meta["epochs_run"] == 2 and checked["model"] == model
    restored, ckpt = trainer_mod.load_trained_model(workspace.runs / meta["run_id"])
    assert not restored.training and ckpt["epoch"] == meta["best"]["epoch"]
    assert {"run_id", "model", "model_config", "model_state", "stats", "data_config", "eval_grid",
            "breslow", "epoch", "config", "config_hash", "fold_spec", "inner_val_fold"} <= set(ckpt)
    assert ckpt["stats"]["cuts"] == meta["cuts"]
    assert cfg["data"]["baseline_aux"] and cfg["model_config"]["baseline_aux_head"]
    aux = meta["baseline_aux"]
    assert aux["n_non_primary"] == N_NON_PRIMARY
    assert aux["n_patients"] == aux["n_from_training_role"] + N_NON_PRIMARY
    assert aux["lambda_baseline_aux"] == cfg["loss"]["lambda_baseline_aux"] == 0.3
    assert meta["model_config"]["baseline_aux_intervals"] == len(aux["cuts"]) - 1
    assert meta["early_stopping"]["monitor"] == "val_composite_auc" and meta["biomarker_skip"]["n_features"] > 0
    records = [json.loads(line) for line in (workspace.runs / "t_lmdsurv_f00_s0" / "metrics.jsonl").read_text()
               .splitlines()]
    assert all(math.isfinite(r["train_baseline_aux"]) for r in records)
    # idempotent: a finished run with the same configuration is not retrained
    again = train_fold(cfg, 0, 0, "cpu", experiment="t", paths=workspace)
    assert again["finished"] == meta["finished"]


def test_honest_broker_mode(workspace: Paths) -> None:
    cfg = prepare_config(BASE_CONFIG, SMALL)
    train_fold(cfg, "hb", 0, "cpu", experiment="t", paths=workspace)
    meta = _check_run(workspace, "t_lmdsurv_hb_s0", fold_is_hb=True)
    pred = pd.read_parquet(workspace.runs / "t_lmdsurv_hb_s0" / "predictions.parquet")
    assert (pred["partition"] == HONEST_BROKER).all() and len(pred) == 12 and meta["fold"] == "hb"


def test_composite_monitor_with_min_best_epoch(workspace: Paths) -> None:
    cfg = prepare_config(BASE_CONFIG, SMALL + ["train.epochs=3", "train.monitor=val_composite",
                                                               "train.composite_weight=0.3", "train.min_best_epoch=2",
                                                               "name=composite"])
    meta = train_fold(cfg, 1, 0, "cpu", experiment="t", paths=workspace)
    _check_run(workspace, "t_composite_f01_s0")
    assert meta["early_stopping"] == {"monitor": "val_composite", "mode": "min", "composite_weight": 0.3,
                                      "definition": "val_ibs - composite_weight * (val_cindex - 0.5)",
                                      "min_best_epoch": 2, "min_epochs": 1, "patience": 25, "min_delta": 1e-4}
    records = [json.loads(line) for line in (workspace.runs / "t_composite_f01_s0" / "metrics.jsonl").read_text()
               .splitlines()]
    for r in records:
        assert r["val_composite"] == pytest.approx(r["val_ibs"] - 0.3 * (r["val_cindex"] - 0.5))
    best = meta["best"]
    assert best["monitor"] == "val_composite" and best["epoch"] >= 2
    assert best["value"] == pytest.approx(records[best["epoch"] - 1]["val_composite"])
    assert best["value"] <= min(r["val_composite"] for r in records[1:]) + 1e-4


def test_resume_after_interruption(workspace: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = prepare_config(BASE_CONFIG, SMALL + ["train.epochs=3", "name=resume"])
    original = trainer_mod.survival_metrics
    calls = {"n": 0}

    def failing(*args, **kwargs):  # noqa: ANN002, ANN003
        calls["n"] += 1
        if calls["n"] == 3:  # validation metrics of epoch 2 (val + test per epoch)
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "survival_metrics", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        train_fold(cfg, 2, 0, "cpu", experiment="t", paths=workspace)
    run = workspace.runs / "t_resume_f02_s0"
    assert json.loads((run / "meta.json").read_text())["state"] == "failed"
    assert (run / "last.pt").exists()
    monkeypatch.setattr(trainer_mod, "survival_metrics", original)
    meta = train_fold(cfg, 2, 0, "cpu", experiment="t", paths=workspace)
    assert meta["state"] == "done"
    _check_run(workspace, "t_resume_f02_s0")
    epochs = [json.loads(line)["epoch"] for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert epochs == [1, 2, 3]


def test_gpu_memory_fields_only_on_cuda() -> None:
    from lmdsurv.train.trainer import gpu_memory_mb

    assert gpu_memory_mb(torch.device("cpu")) == {}
    if torch.cuda.is_available():
        mem = gpu_memory_mb(torch.device("cuda:0"))
        assert set(mem) == {"gpu_mem_peak_mb", "gpu_mem_reserved_mb"} and mem["gpu_mem_peak_mb"] >= 0


# ------------------------------------------------------------------------------- discrimination options
DISCRIMINATION_OVERRIDES = [
    "model_config.biomarker_skip=true", "model_config.biomarker_skip_clinical=true",
    "model_config.biomarker_skip_dropout=0.1", "model_config.deep_path_scale=0.5",
    "loss.lambda_horizon=0.5", "train.monitor=val_composite_auc", "train.composite_auc_weight=0.3",
    "eval.tta_passes=2",
]


def test_discrimination_option_defaults_and_validation() -> None:
    from lmdsurv.train.trainer import OPTIONAL_EVAL_SETTINGS, OPTIONAL_TRAIN_SETTINGS

    base = resolve_config({})
    assert not {"biomarker_skip", "biomarker_skip_clinical", "biomarker_skip_dropout",
                "deep_path_scale"} & set(base["model_config"])
    assert not {"lambda_horizon", "horizon_days"} & set(base["loss"])
    assert not {"composite_auc_weight"} & set(base["train"])
    assert not set(OPTIONAL_EVAL_SETTINGS) & set(base["eval"])
    assert OPTIONAL_TRAIN_SETTINGS["composite_auc_weight"] == 0.2 and OPTIONAL_EVAL_SETTINGS["tta_passes"] == 0
    for bad in ("eval.tta_passes=-1", "eval.tta_passes=1.5", "eval.tta_pet_jitter=0.6",
                "eval.tta_max_translation_vox=-2", "train.composite_auc_weight=-1"):
        with pytest.raises(ValueError, match=bad.split("=")[0].split(".")[1]):
            prepare_config(BASE_CONFIG, [bad, "train.monitor=val_composite_auc"])


def test_composite_auc_monitor() -> None:
    rec = {"val_ibs": 0.18, "val_cindex": 0.70, "val_auc_1y": 0.80}
    stop = EarlyStopping("val_composite_auc", composite_weight=0.2, min_epochs=1)
    assert stop.composite_auc_weight == 0.2 and stop.mode == "min"
    assert stop.value(rec) == pytest.approx(0.18 - 0.2 * 0.2 - 0.2 * 0.3)
    heavy = EarlyStopping("val_composite_auc", composite_weight=0.1, composite_auc_weight=0.5)
    assert heavy.value(rec) == pytest.approx(0.18 - 0.1 * 0.2 - 0.5 * 0.3)
    assert math.isnan(stop.value({**rec, "val_auc_1y": None}))
    assert math.isnan(stop.value({**rec, "val_cindex": float("nan")}))
    # a better 1-year AUC can outweigh a slightly worse IBS
    assert stop.value({"val_ibs": 0.19, "val_cindex": 0.70, "val_auc_1y": 0.90}) < stop.value(rec)
    assert stop.to_dict() == {"monitor": "val_composite_auc", "mode": "min", "composite_weight": 0.2,
                              "composite_auc_weight": 0.2,
                              "definition": "val_ibs - composite_weight * (val_cindex - 0.5) "
                                            "- composite_auc_weight * (val_auc_1y - 0.5)",
                              "min_best_epoch": 0, "min_epochs": 1, "patience": 25, "min_delta": 1e-4}
    tcfg = resolve_config({"train": {"monitor": "val_composite_auc", "composite_auc_weight": 0.4}})["train"]
    assert EarlyStopping.from_train_config(tcfg).composite_auc_weight == 0.4
    assert "composite_auc_weight" not in EarlyStopping("val_composite").to_dict()


def test_horizon_targets_status_weights_and_interpolation() -> None:
    from lmdsurv.survival.metrics import CensoringKM
    from lmdsurv.train.trainer import horizon_targets

    ref_t = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 800.0, 900.0, 1000.0])
    ref_e = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    t = np.array([200.0, 300.0, 500.0, 800.0, 1000.0])
    e = np.array([0, 1, 1, 0, 0])
    cuts = np.array([0.0, 200.0, 365.25, 600.0, 730.5, 1200.0])
    tgt = horizon_targets(t, e, cuts, [365.25, 730.5, 5000.0], ref_t, ref_e)
    np.testing.assert_array_equal(tgt.horizons, [365.25, 730.5])  # beyond the grid: dropped
    np.testing.assert_array_equal(tgt.status, [[0, 0], [1, 1], [0, 1], [0, 0], [0, 0]])
    g = CensoringKM(ref_t, ref_e)
    w = tgt.weight
    assert w[0, 0] == 0 and w[0, 1] == 0                                        # censored before both
    assert w[1, 0] == pytest.approx(1 / g(np.array([300.0]), left_limit=True)[0])  # death by 1 y
    assert w[2, 0] == pytest.approx(1 / g(np.array([365.25]))[0])                # alive at 1 y
    assert w[3, 1] == pytest.approx(1 / g(np.array([730.5]))[0]) and w[3, 0] == w[2, 0]
    np.testing.assert_allclose(tgt.interp, [[0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]])
    mid = horizon_targets(t, e, cuts, [482.625], ref_t, ref_e).interp
    np.testing.assert_allclose(mid, [[0, 0, 0.5, 0.5, 0, 0]])
    batch = {"index": torch.tensor([3, 1])}
    out = tgt.attach(batch)
    np.testing.assert_array_equal(out["horizon_status"].numpy(), tgt.status[[3, 1]])
    assert out["horizon_interp"].shape == (2, 2, 6) and out["index"] is batch["index"]
    with pytest.raises(ValueError, match="horizon_days"):
        horizon_targets(t, e, cuts, [2000.0], ref_t, ref_e)


class _Loader:
    """Minimal loader over pre-collated batches (``predict`` needs ``dataset`` and iteration)."""

    def __init__(self, batches: list[dict]) -> None:
        self.batches = batches
        self.dataset = range(sum(len(b["dt"]) for b in batches))

    def __iter__(self):
        return iter(self.batches)


def test_test_time_augmentation_is_reproducible_and_flip_free() -> None:
    from lmdsurv.models import LMDSurv, make_synthetic_batch
    from lmdsurv.models import LossConfig as LC
    from lmdsurv.train.trainer import TestTimeAugmentation, predict

    tta = TestTimeAugmentation.from_eval_config(resolve_config({"eval": {"tta_passes": 4}})["eval"], seed=1)
    assert tta.enabled and tta.passes == 4 and tta.max_translation_vox == 2.0 and tta.pet_jitter == 0.05
    aug = tta.augment_config()
    assert aug.flip_prob == 0.0 and aug.flip_axes == () and aug.max_rotation_deg == 0.0
    assert aug.p_noise == 0.0 and aug.p_spatial == 1.0
    assert not TestTimeAugmentation.from_eval_config(resolve_config({})["eval"]).enabled
    assert tta.to_dict()["flips"] == "none"
    torch.manual_seed(0)
    model = LMDSurv({"encoder_widths": (8, 16), "encoder_depths": (1, 1)})
    batch = make_synthetic_batch(4, seed=2)
    loader = _Loader([batch])
    plain = predict(model, loader, torch.device("cpu"), None, LC(), compute_loss=True)
    once = predict(model, loader, torch.device("cpu"), None, LC(), tta=TestTimeAugmentation(passes=1))
    a = predict(model, loader, torch.device("cpu"), None, LC(), tta=tta)
    b = predict(model, loader, torch.device("cpu"), None, LC(), tta=tta)
    np.testing.assert_array_equal(plain.risk, once.risk)
    np.testing.assert_array_equal(a.risk, b.risk)
    np.testing.assert_array_equal(a.surv_k, b.surv_k)
    assert not np.allclose(a.risk, plain.risk)
    assert a.loss == pytest.approx(plain.loss)  # objective on the unaugmented pass
    # the augmented passes keep unobserved crops at zero
    shifted = tta.augmenter()(batch, REGIONS)
    heart_absent = ~batch["heart/observed"]
    assert torch.all(shifted["heart/pet"][heart_absent] == 0)


def test_discrimination_options_train_and_log(workspace: Paths) -> None:
    cfg = prepare_config(CONFIG_DIR / "lmdsurv.yaml", SMALL + DISCRIMINATION_OVERRIDES + ["name=discrim"])
    meta = train_fold(cfg, 3, 0, "cpu", experiment="t", paths=workspace)
    checked = _check_run(workspace, "t_discrim_f03_s0")
    assert meta["model_config"]["biomarker_skip"] and meta["model_config"]["deep_path_scale"] == 0.5
    skip = meta["biomarker_skip"]
    assert skip["n_features"] == 45 and skip["n_parameters"] == 45 * (meta["n_intervals"] + 1)
    assert 0 < skip["burden_absent_post_fraction"] < 1
    assert meta["horizon_loss"] == {"lambda_horizon": 0.5, "horizon_days": [365.25, 730.5]}
    assert meta["tta"]["passes"] == 2
    assert checked["early_stopping"]["monitor"] == "val_composite_auc"
    assert checked["early_stopping"]["composite_auc_weight"] == 0.3
    records = [json.loads(line) for line in (workspace.runs / "t_discrim_f03_s0" / "metrics.jsonl").read_text()
               .splitlines()]
    for r in records:
        assert math.isfinite(r["train_horizon"]) and r["train_horizon"] > 0
        if r["val_auc_1y"] is not None:
            assert r["val_composite_auc"] == pytest.approx(
                r["val_ibs"] - 0.2 * (r["val_cindex"] - 0.5) - 0.3 * (r["val_auc_1y"] - 0.5))
    model, ckpt = trainer_mod.load_trained_model(workspace.runs / "t_discrim_f03_s0")
    assert model.uses_biomarker_skip and torch.all(model.skip_sd > 0)
    assert torch.equal(model.skip_mean, ckpt["model_state"]["skip_mean"])
