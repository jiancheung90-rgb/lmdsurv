"""Tests for pretreatment survival supervision (data.baseline_aux).

Synthetic workspaces with a cohort table that marks baseline-eligible patients outside the primary
cohort; models are tiny and trained for two epochs on the CPU.
"""
from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from lmdsurv.config import REGIONS, Paths, patient_id_from_case
from lmdsurv.datasets import DataConfig, LandmarkDataset, fold_patient_ids, load_cohort, make_synthetic_workspace
from lmdsurv.models import LMDSurv, LMDSurvConfig, collate_samples, make_synthetic_batch
from lmdsurv.models.heads import BaselineSurvivalHead, pre_visit_token_mean
from lmdsurv.models.losses import LossOutput
from lmdsurv.survival.splits import DEVELOPMENT, make_or_load_splits
from lmdsurv.train.pretreatment import (
    BaselineAuxDataset,
    BaselineAuxiliary,
    BaselineAuxSettings,
    auxiliary_membership,
    baseline_aux_loss,
    load_baseline_cohort,
)
from lmdsurv.train.run_experiment import CONFIG_DIR, prepare_config
from lmdsurv.train.trainer import config_hash, load_trained_model, resolve_config, run_id_for_config, train_fold

torch.set_num_threads(min(8, torch.get_num_threads()))

SMALL = [
    "train.min_best_epoch=0", "train.epochs=2", "train.warmup_epochs=1", "train.min_epochs=1",
    "train.eval_batch_size=32", "data.organ_size=16", "data.lesion_size=12", "data.n_outer=4", "data.n_inner=3",
    "data.preload_threads=2", "model_config.encoder_widths=[8,16]", "model_config.encoder_depths=[1,1]",
]
ON = ["data.baseline_aux=true", "model_config.baseline_aux_head=true", "loss.lambda_baseline_aux=0.5"]
OFF = ["data.baseline_aux=false", "model_config.baseline_aux_head=false", "loss.lambda_baseline_aux=0.0"]
DATA_CFG = DataConfig(organ_size=16, lesion_size=12, n_outer=4, n_inner=3, preload_threads=2)
TINY_MODEL = dict(encoder_widths=(8, 16), encoder_depths=(1, 1), embed_dim=16, lesion_attention_dim=8,
                  attention_dim=16, patient_dim=24, aux_hidden=8, n_intervals=6, dropout=0.0)

#: Patients (by position in the synthetic case order) given a non-primary or ineligible status.
N_NON_PRIMARY_DEV = 6
N_NON_PRIMARY_HB = 3


def _add_baseline_columns(paths: Paths) -> dict[str, list[int]]:
    """Rewrite the synthetic cohort table with baseline-eligibility and pretreatment-scan columns.

    The first development cases become baseline-eligible patients outside the primary cohort
    (their post-treatment crops are removed), as do some honest-broker cases; one development case
    is not baseline-eligible. Returns the case numbers of each group.
    """
    cohort = pd.read_parquet(paths.derived / "cohort.parquet")
    ends = pd.read_parquet(paths.derived / "endpoints.parquet").set_index("patient_id")
    clin = pd.read_parquet(paths.derived / "clinical.parquet").set_index("patient_id")
    cohort["case"] = [int(p.rsplit("-", 1)[-1]) for p in cohort["patient_id"]]
    dev = cohort.loc[cohort["partition"] == "sample", "case"].tolist()
    hb = cohort.loc[cohort["partition"] == "honest_broker", "case"].tolist()
    groups = {"non_primary_dev": dev[:N_NON_PRIMARY_DEV], "non_primary_hb": hb[:N_NON_PRIMARY_HB],
              "ineligible_dev": dev[N_NON_PRIMARY_DEV:N_NON_PRIMARY_DEV + 1]}
    non_primary = set(groups["non_primary_dev"]) | set(groups["non_primary_hb"])
    ineligible = set(groups["ineligible_dev"])
    cohort["os_days"] = ends.loc[cohort["patient_id"], "os_days"].to_numpy()
    cohort["os_event"] = ends.loc[cohort["patient_id"], "os_event"].to_numpy().astype(float)
    cohort["pre_day"] = clin.loc[cohort["patient_id"], "pre_pet_day"].to_numpy() - 15.0
    cohort["baseline_eligible"] = ~cohort["case"].isin(ineligible)
    cohort["primary_cohort"] = ~cohort["case"].isin(non_primary | ineligible)
    cohort.drop(columns="case").to_parquet(paths.derived / "cohort.parquet", index=False)
    for case in non_primary:
        shutil.rmtree(paths.crops / patient_id_from_case(case) / "post")
    return groups


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> tuple[Paths, dict[str, list[int]]]:
    paths = make_synthetic_workspace(tmp_path_factory.mktemp("ws_baseline"), n_development=40, n_honest_broker=12,
                                     organ_size=16, lesion_size=12, seed=1)
    return paths, _add_baseline_columns(paths)


# ------------------------------------------------------------------------------- settings
def test_pretreatment_settings_and_config_hash() -> None:
    base = resolve_config({})
    assert "baseline_aux" not in base["data"] and "baseline_aux_batch_size" not in base["data"]
    assert "lambda_baseline_aux" not in base["loss"] and "baseline_aux_head" not in base["model_config"]
    assert BaselineAuxSettings.from_config(base) == BaselineAuxSettings()
    final = prepare_config(CONFIG_DIR / "lmdsurv.yaml")
    rid, chash = run_id_for_config("bench", final, 0)
    assert rid == "bench_lmdsurv_f00_s0" and BaselineAuxSettings.from_config(final).weight == 0.3
    on = prepare_config(CONFIG_DIR / "lmdsurv.yaml", ON)
    assert config_hash(on) != chash
    settings = BaselineAuxSettings.from_config(on)
    assert settings.enabled and settings.head and settings.weight == 0.5 and settings.batch_size is None


@pytest.mark.parametrize("overrides, match", [
    (["data.baseline_aux=true"], "baseline_aux_head"),
    (["data.baseline_aux=true", "model_config.baseline_aux_head=true"], "lambda_baseline_aux > 0"),
    (["model_config.baseline_aux_head=true"], "requires data.baseline_aux"),
    (["loss.lambda_baseline_aux=0.2"], "requires data.baseline_aux"),
    (ON + ["data.baseline_aux_batch_size=0"], "baseline_aux_batch_size"),
    (ON + ["loss.lambda_baseline_aux=-1"], "non-negative"),
])
def test_inconsistent_settings_are_rejected(overrides: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        prepare_config(CONFIG_DIR / "lmdsurv.yaml", OFF + overrides)


# ------------------------------------------------------------------------------- model
def test_pre_visit_token_mean() -> None:
    z = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).view(2, 3, 2, 2)
    obs = torch.tensor([[[True, True], [False, True], [True, False]], [[False, False]] * 3])
    out = pre_visit_token_mean(z, obs)
    torch.testing.assert_close(out[0], (z[0, 0, 0] + z[0, 2, 0]) / 2)
    assert torch.all(out[1] == 0)


def test_baseline_head_is_additive_and_ignores_the_post_treatment_visit() -> None:
    batch = make_synthetic_batch(4, organ_size=16, lesion_size=12, n_intervals=6, seed=2)
    torch.manual_seed(0)
    plain = LMDSurv(LMDSurvConfig(**TINY_MODEL)).eval()
    assert plain.baseline_aux_head is None
    for mode in ("pre_mean", "pooled"):
        torch.manual_seed(0)
        model = LMDSurv(LMDSurvConfig(**TINY_MODEL, baseline_aux_head=True, baseline_aux_input=mode,
                                      baseline_aux_intervals=5, baseline_aux_hidden=4 if mode == "pooled" else 0))
        model.eval()
        assert isinstance(model.baseline_aux_head, BaselineSurvivalHead)
        state = model.state_dict()
        for key, value in plain.state_dict().items():  # shared parameters are initialised identically
            torch.testing.assert_close(state[key], value)
        assert {k for k in state if k not in plain.state_dict()} == {k for k in state if k.startswith("baseline_aux_head.")}
        with torch.no_grad():
            out, ref = model(batch), plain(batch)
            for key in ("hazard_logits", "risk", "aux", "region_attention"):
                torch.testing.assert_close(out[key], ref[key])
            assert out["baseline_hazard_logits"].shape == (4, 5)
            altered = dict(batch)
            for region in REGIONS:
                for name in ("pet", "ct", "q"):
                    t = batch[f"{region}/{name}"].clone()
                    t[:, 1] = t[:, 1] * 3.0 + 1.0
                    altered[f"{region}/{name}"] = t
            moved = model(altered)
        torch.testing.assert_close(moved["baseline_hazard_logits"], out["baseline_hazard_logits"])
        assert not torch.allclose(moved["hazard_logits"], out["hazard_logits"])
        model.train()
        loss = baseline_aux_loss(model(batch), {"baseline_interval": torch.tensor([0, 1, 4, 2]),
                                                "baseline_event": torch.tensor([1.0, 0.0, 1.0, 0.0])})
        loss.backward()
        assert math.isfinite(float(loss.detach())) and model.baseline_aux_head.hazard.linear.weight.grad is not None
        assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.pet_encoder.parameters())
    with pytest.raises(ValueError, match="visits"):
        LMDSurvConfig(baseline_aux_head=True, visits="post")
    with pytest.raises(ValueError, match="baseline_aux_input"):
        LMDSurvConfig(baseline_aux_input="mean")


# ------------------------------------------------------------------------------- cohort and membership
def test_load_baseline_cohort(workspace: tuple[Paths, dict[str, list[int]]]) -> None:
    paths, groups = workspace
    table = load_baseline_cohort(paths, DATA_CFG)
    raw = pd.read_parquet(paths.derived / "cohort.parquet")
    assert (table["partition"] == DEVELOPMENT).all()
    assert len(table) == int((raw["partition"] == "sample").sum()) - len(groups["ineligible_dev"])
    assert not set(table["case"]) & set(groups["ineligible_dev"])
    hb_cases = {int(p.rsplit("-", 1)[-1]) for p in raw.loc[raw["partition"] == "honest_broker", "patient_id"]}
    assert not set(table["case"]) & hb_cases
    assert table.attrs["n_honest_broker_dropped"] == len(hb_cases)
    assert set(table.loc[~table["primary"], "case"]) == set(groups["non_primary_dev"])
    by_id = raw.set_index("patient_id")
    np.testing.assert_allclose(table["time"], by_id.loc[table["patient_id"], "os_days"] - by_id.loc[
        table["patient_id"], "pre_day"])
    assert (table["time"] > 0).all()


def test_auxiliary_membership_and_exclusion_checks() -> None:
    baseline = pd.DataFrame({"patient_id": [f"P-{c}" for c in range(1, 9)], "case": range(1, 9),
                             "partition": DEVELOPMENT, "event": [1, 0, 1, 1, 0, 1, 0, 1]})
    primary = ["P-1", "P-2", "P-3", "P-4", "P-5", "P-20"]
    m = auxiliary_membership(baseline, primary, ["P-1", "P-2", "P-9"], {"validation": ["P-3"], "test": ["P-4", "P-5"]},
                             honest_broker_cases=[20])
    assert m.patient_ids == ["P-1", "P-2", "P-6", "P-7", "P-8"]
    assert m.counts["n_from_training_role"] == 2 and m.counts["n_non_primary"] == 3
    assert m.counts["n_training_role_not_baseline_eligible"] == 1
    assert m.counts["n_validation_excluded"] == 1 and m.counts["n_test_excluded"] == 2
    assert m.counts["n_events"] == 3
    with pytest.raises(ValueError, match="validation"):
        auxiliary_membership(baseline, primary, ["P-1"], {"validation": ["P-7"]})
    with pytest.raises(ValueError, match="honest-broker"):
        auxiliary_membership(baseline, primary, ["P-1"], {}, honest_broker_cases=[6])
    other = baseline.assign(partition=["honest_broker"] + [DEVELOPMENT] * 7)
    with pytest.raises(ValueError, match="non-development"):
        auxiliary_membership(other, primary, ["P-1"], {})


def test_baseline_dataset_masks_the_post_treatment_visit(workspace: tuple[Paths, dict[str, list[int]]]) -> None:
    paths, groups = workspace
    cohort = load_cohort(paths, DATA_CFG)
    splits = make_or_load_splits(cohort, path=paths.derived / "splits.json", n_outer=4, n_inner=3)
    train = LandmarkDataset(cohort, splits, 0, "train", DATA_CFG, paths=paths)
    table = load_baseline_cohort(paths, DATA_CFG)
    ids = sorted(set(train.patient_ids[:10]) | set(table.loc[~table["primary"], "patient_id"]))
    ds = BaselineAuxDataset(table, ids, DATA_CFG, stats=train.stats, store=train.store, paths=paths)
    assert ds.patient_ids == ids and len(ds) == len(ids)
    assert ds.baseline_cuts[-1] == pytest.approx(ds.time.max()) and ds.n_baseline_intervals >= 2
    batch = collate_samples([ds[i] for i in range(len(ds))])
    assert not {"interval", "event", "time", "aux_target"} & set(batch)
    assert int(batch["baseline_interval"].max()) < ds.n_baseline_intervals
    np.testing.assert_allclose(batch["baseline_time"].numpy(), ds.time, rtol=1e-6)
    for region in REGIONS:
        assert not batch[f"{region}/observed"][:, 1].any()
        for name in ("pet", "ct", "mask", "q"):
            assert batch[f"{region}/{name}"][:, 1].abs().sum() == 0
    assert batch["lesion/observed"][:, 0].all() and batch["thorax/pet"][:, 0].abs().sum() > 0
    assert not batch["lesion/instance_valid"][:, 1].any()
    # pretreatment inputs equal those of the landmark dataset
    i = ds.patient_ids.index(train.patient_ids[0])
    torch.testing.assert_close(ds[i]["thorax/pet"][0], train[0]["thorax/pet"][0])


# ------------------------------------------------------------------------------- training
def _records(paths: Paths, run_id: str) -> list[dict]:
    return [json.loads(line) for line in (paths.runs / run_id / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("fold, mode", [("inner1", "pre_mean"), (2, "pooled")])
def test_training_with_baseline_auxiliary(workspace: tuple[Paths, dict[str, list[int]]], fold: str | int,
                                          mode: str) -> None:
    paths, groups = workspace
    overrides = SMALL + ON + ["eval.predict_test=false", "data.baseline_aux_batch_size=6",
                              f"model_config.baseline_aux_input={mode}"]
    cfg = prepare_config(CONFIG_DIR / "lmdsurv.yaml", overrides)
    meta = train_fold(cfg, fold, 0, "cpu", experiment="t", paths=paths)
    run_dir = paths.runs / meta["run_id"]
    assert meta["state"] == "done" and not (run_dir / "predictions.parquet").exists()
    aux = meta["baseline_aux"]
    cohort = load_cohort(paths, DATA_CFG)
    splits = make_or_load_splits(cohort, path=paths.derived / "splits.json", n_outer=4, n_inner=3)
    dataset_fold = "hb" if isinstance(fold, str) else fold
    j = 1 if fold == "inner1" else 0
    train_ids = fold_patient_ids(splits, dataset_fold, "train", j)
    held_out = set(fold_patient_ids(splits, dataset_fold, "val", j)) | set(fold_patient_ids(splits, dataset_fold,
                                                                                              "test", j))
    raw = pd.read_parquet(paths.derived / "cohort.parquet")
    hb_ids = {p for p, part in zip(raw["patient_id"], raw["partition"]) if part == "honest_broker"}
    used = set(aux["patients"])
    assert not used & held_out and not used & hb_ids and not used & set(splits.honest_broker)
    non_primary = {f"ACRIN-NSCLC-FDG-PET-{c}" for c in groups["non_primary_dev"]}
    assert non_primary <= used
    assert used == set(train_ids) | non_primary
    assert aux["n_patients"] == len(used) and aux["n_non_primary"] == N_NON_PRIMARY_DEV
    assert aux["n_honest_broker_rows_dropped"] == len(hb_ids)
    assert meta["model_config"]["baseline_aux_head"] and meta["model_config"]["baseline_aux_input"] == mode
    assert meta["model_config"]["baseline_aux_intervals"] == len(aux["cuts"]) - 1
    records = _records(paths, meta["run_id"])
    assert len(records) == 2 and all(math.isfinite(r["train_baseline_aux"]) for r in records)
    assert "baseline_aux" not in json.dumps({k: v for k, v in records[0].items() if k.startswith("val")})
    model, ckpt = load_trained_model(run_dir)
    assert model.baseline_aux_head is not None and "baseline_aux" not in ckpt["data_config"]
    val = pd.read_parquet(run_dir / "val_predictions.parquet")
    assert np.isfinite(val["risk"]).all() and not set(val["patient_id"]) & used


def test_training_is_unchanged_when_off_and_deterministic_when_on(
        workspace: tuple[Paths, dict[str, list[int]]]) -> None:
    paths, _ = workspace
    cfg = prepare_config(CONFIG_DIR / "lmdsurv.yaml", SMALL + OFF + ["eval.predict_test=false"])
    meta = train_fold(cfg, 1, 0, "cpu", experiment="off", paths=paths)
    assert "baseline_aux" not in meta and "baseline_aux_head" in meta["model_config"]
    assert not meta["model_config"]["baseline_aux_head"]
    assert all("train_baseline_aux" not in r for r in _records(paths, meta["run_id"]))
    # the auxiliary batches of an epoch depend only on the seed and the epoch
    on = prepare_config(CONFIG_DIR / "lmdsurv.yaml", SMALL + ON)
    first = train_fold(on, 1, 0, "cpu", experiment="on", paths=paths)
    again = train_fold(on, 1, 0, "cpu", experiment="on2", paths=paths)
    r1, r2 = _records(paths, first["run_id"]), _records(paths, again["run_id"])
    for a, b in zip(r1, r2):
        assert a["train_baseline_aux"] == pytest.approx(b["train_baseline_aux"], rel=1e-5)


def test_add_loss_combines_the_terms(workspace: tuple[Paths, dict[str, list[int]]]) -> None:
    paths, _ = workspace
    cohort = load_cohort(paths, DATA_CFG)
    splits = make_or_load_splits(cohort, path=paths.derived / "splits.json", n_outer=4, n_inner=3)
    train = LandmarkDataset(cohort, splits, 3, "train", DATA_CFG, paths=paths)
    val = LandmarkDataset(cohort, splits, 3, "val", DATA_CFG, stats=train.stats, store=train.store, paths=paths)
    cfg = prepare_config(CONFIG_DIR / "lmdsurv.yaml", SMALL + ON)
    aux = BaselineAuxiliary.for_run(cfg, DATA_CFG, cohort, splits, 3, train, val, paths, seed=0)
    assert aux is not None and aux.counts["n_validation_excluded"] == len(val)
    model_cfg = aux.model_run_config(cfg)["model_config"]
    model = LMDSurv(LMDSurvConfig(**{**TINY_MODEL, "baseline_aux_head": True,
                                     "baseline_aux_intervals": model_cfg["baseline_aux_intervals"]}))
    aux.init_head(model)
    aux.start_epoch(1)
    res = LossOutput(total=torch.tensor(1.0), terms={"dt_nll": 1.0})
    out = aux.add_loss(res, model, torch.device("cpu"), None)
    assert set(out.terms) == {"dt_nll", "baseline_aux"}
    assert float(out.total.detach()) == pytest.approx(1.0 + 0.5 * out.terms["baseline_aux"], rel=1e-5)
    assert BaselineAuxiliary.for_run(prepare_config(CONFIG_DIR / "lmdsurv.yaml", SMALL + OFF), DATA_CFG, cohort, splits,
                                     3, train, val, paths, seed=0) is None
