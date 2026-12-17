"""Tests for the neural survival models, heads, losses and batch utilities (synthetic data)."""
from __future__ import annotations

import math

import pytest
import torch

from lmdsurv.config import REGIONS
from lmdsurv.models import (MODEL_NAMES, LMDSurv, LMDSurvConfig, LossConfig, build_model,
                            collate_samples, compute_objective, count_parameters, make_synthetic_batch,
                            region_key, risk_from_outputs, survival_from_outputs, validate_batch)
from lmdsurv.models.encoders import AttentionPooling, ResidualEncoder3d, masked_global_average_pool
from lmdsurv.models.heads import hazards_to_survival
from lmdsurv.models.lmdsurv import ElapsedTimeEmbedding
from lmdsurv.models.losses import (attention_entropy_deficit, cox_partial_nll,
                                   discrete_time_nll, left_truncated_cox_nll, masked_mse)

torch.set_num_threads(min(8, torch.get_num_threads()))


@pytest.fixture(scope="module")
def batch() -> dict:
    return make_synthetic_batch(6, seed=1)


# ------------------------------------------------------------------------------- batch
def test_synthetic_batch_layout(batch: dict) -> None:
    validate_batch(batch, require_targets=True)
    assert batch["lesion/pet"].shape[:3] == (6, 2, 3)
    assert batch["tumour_burden/pet"].dim() == 6
    # observed post-treatment scan without residual lesion
    assert batch["lesion/observed"][1, 1] and not batch["lesion/instance_valid"][1, 1].any()
    assert not batch["tumour_burden/observed"][1, 1]
    assert not batch["heart/observed"][2].any()
    assert int(batch["interval"].max()) < 12 and int(batch["interval"].min()) >= 0


def test_validate_batch_rejects_missing_key(batch: dict) -> None:
    broken = dict(batch)
    del broken["heart/pet"]
    with pytest.raises(ValueError):
        validate_batch(broken)


def test_collate_pads_lesion_instances() -> None:
    full = make_synthetic_batch(2, n_lesions=3, seed=2)
    s0 = {k: v[0] for k, v in full.items()}
    s1 = {k: v[1] for k, v in full.items()}
    s1 = {k: (v[:, :1] if k.startswith("lesion/") and k not in ("lesion/observed", "lesion/region_id") else v)
          for k, v in s1.items()}
    out = collate_samples([s0, s1])
    assert out["lesion/pet"].shape[:3] == (2, 2, 3)
    assert not out["lesion/instance_valid"][1, :, 1:].any()
    validate_batch(out)


# ---------------------------------------------------------------------------- encoders
def test_masked_gap_weights_and_fallback() -> None:
    feats = torch.arange(8.0).view(1, 1, 2, 2, 2).repeat(2, 1, 1, 1, 1)
    mask = torch.zeros(2, 1, 2, 2, 2)
    mask[0, 0, 0, 0, 0] = 1.0
    pooled = masked_global_average_pool(feats, mask)
    assert pooled[0, 0] == pytest.approx(0.0)
    assert pooled[1, 0] == pytest.approx(3.5)  # empty mask -> plain average


def test_encoder_shapes() -> None:
    enc = ResidualEncoder3d(1, widths=(8, 16), depths=(1, 2))
    x = torch.randn(3, 1, 16, 16, 16)
    assert enc(x, (x > 0).float()).shape == (3, 16)


def test_attention_pooling_is_permutation_invariant() -> None:
    pool = AttentionPooling(5, 4)
    x = torch.randn(2, 4, 5)
    mask = torch.tensor([[True, True, False, True], [True, False, False, False]])
    y, w = pool(x, mask)
    perm = torch.tensor([3, 0, 2, 1])
    y2, _ = pool(x[:, perm], mask[:, perm])
    assert torch.allclose(y, y2, atol=1e-6)
    assert torch.allclose(w.sum(-1), torch.ones(2))
    assert (w[~mask] == 0).all()


def test_time_embedding_fit() -> None:
    emb = ElapsedTimeEmbedding(n_rbf=3)
    emb.fit(torch.linspace(60, 240, 101))
    assert emb.centres.shape == (3,)
    assert torch.all(torch.diff(emb.centres) > 0)
    out = emb(torch.tensor([0.0, 120.0]))
    assert out.shape == (2, 4)
    assert out[0, 0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------- LMD-Surv
def test_lmdsurv_parameter_budget() -> None:
    n = count_parameters(LMDSurv())
    assert 2_000_000 <= n <= 3_000_000, n


def test_lmdsurv_outputs_and_attention_mask(batch: dict) -> None:
    model = LMDSurv().eval()
    with torch.no_grad():
        out = model(batch)
    b, k, r = 6, 12, len(REGIONS)
    assert out["hazard_logits"].shape == (b, k)
    assert out["region_attention"].shape == (b, r)
    assert out["risk"].shape == (b,)
    assert out["aux"].shape == (b, 6)
    surv = out["survival"]
    assert torch.all(surv[:, 1:] <= surv[:, :-1] + 1e-6)
    alpha = out["region_attention"]
    assert torch.allclose(alpha.sum(-1), torch.ones(b), atol=1e-5)
    heart = REGIONS.index("heart")
    assert alpha[2, heart] == 0 and not out["region_eligible"][2, heart]
    # tumour burden of the no-residual patient is still eligible through its baseline visit
    assert out["region_eligible"][1, REGIONS.index("tumour_burden")]
    assert torch.isfinite(out["embedding"]).all()


def test_lmdsurv_ignores_unobserved_inputs(batch: dict) -> None:
    model = LMDSurv().eval()
    altered = dict(batch)
    for field in ("pet", "ct", "q"):
        key = region_key("heart", field)
        t = batch[key].clone()
        t[2] = torch.randn_like(t[2]) * 10
        altered[key] = t
    pet = batch["lesion/pet"].clone()
    pet[0, :, -1] = 5.0  # padded lesion slot
    altered["lesion/pet"] = pet
    with torch.no_grad():
        a, c = model(batch), model(altered)
    assert torch.allclose(a["risk"], c["risk"], atol=1e-5)
    assert torch.allclose(a["hazard_logits"], c["hazard_logits"], atol=1e-5)


def test_lmdsurv_lesion_permutation_invariance(batch: dict) -> None:
    model = LMDSurv().eval()
    perm = torch.tensor([2, 0, 1])
    permuted = dict(batch)
    for field in ("pet", "ct", "mask", "q", "instance_valid"):
        key = region_key("lesion", field)
        permuted[key] = batch[key][:, :, perm]
    with torch.no_grad():
        a, c = model(batch), model(permuted)
    assert torch.allclose(a["risk"], c["risk"], atol=1e-5)
    assert torch.allclose(a["hazard_logits"], c["hazard_logits"], atol=1e-5)


def test_lmdsurv_missing_clinical_uses_learned_fill(batch: dict) -> None:
    model = LMDSurv().eval()
    altered = dict(batch)
    clin = batch["clinical"].clone()
    clin[batch["clinical_missing"]] = 123.0
    altered["clinical"] = clin
    with torch.no_grad():
        assert torch.allclose(model(batch)["risk"], model(altered)["risk"], atol=1e-5)


@pytest.mark.parametrize("variant", [
    {"gate_mode": "pet"},
    {"gate_mode": "ct"},
    {"regions": ["tumour_burden", "lung_ipsi", "thorax"]},
    {"regions": ["lesion"]},
    {"temporal_components": ["baseline", "residual"]},
    {"region_pooling": "mean", "lesion_pooling": "mean"},
    {"visits": "pre"},
    {"visits": "post"},
    {"use_clinical": False, "use_biomarkers": False, "use_region_embedding": False,
     "use_missing_flags": False},
])
def test_lmdsurv_ablation_variants(batch: dict, variant: dict) -> None:
    model = build_model("lmdsurv", variant)
    out = model(batch)
    loss = compute_objective(out, batch, model.objective, LossConfig())
    loss.total.backward()
    assert math.isfinite(loss.total.item())
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    if variant.get("gate_mode") == "pet":
        assert model.ct_encoder is None
        g = out["gate"]
        assert torch.all(g[~torch.isnan(g)] == 1)
    if variant.get("gate_mode") == "ct":
        assert model.pet_encoder is None


def test_lmdsurv_rbf_centres_from_config() -> None:
    model = LMDSurv(LMDSurvConfig(rbf_centres=(2.0, 4.0)))
    assert model.time_embedding.centres.tolist() == [2.0, 4.0]
    model.fit_time_embedding([90.0, 100.0, 120.0, 150.0])
    assert model.time_embedding.centres.shape == (2,)


def test_lmdsurv_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        LMDSurvConfig(gate_mode="both")
    with pytest.raises(ValueError):
        LMDSurvConfig(regions=("liver",))


def test_lmdsurv_fits_synthetic_signal() -> None:
    torch.manual_seed(0)
    data = make_synthetic_batch(16, seed=3)
    model = build_model("lmdsurv", {"encoder_widths": [8, 16], "encoder_depths": [1, 1], "dropout": 0.0})
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(25):
        loss = compute_objective(model(data), data, model.objective, LossConfig(lambda_aux=0.0))
        opt.zero_grad()
        loss.total.backward()
        opt.step()
        first = first if first is not None else loss.total.item()
    assert loss.total.item() < 0.9 * first


SMALL_LMD = {"encoder_widths": [8, 16], "encoder_depths": [1, 1], "dropout": 0.0, "encoder_dropout": 0.0}


def test_region_dropout_masks_observed_tokens_in_training_only(batch: dict) -> None:
    torch.manual_seed(0)
    model = build_model("lmdsurv", {**SMALL_LMD, "region_dropout": 0.5}).train()
    reference = build_model("lmdsurv", SMALL_LMD)
    reference.load_state_dict(model.state_dict())
    dropped = 0
    for seed in range(5):
        torch.manual_seed(seed)
        out = model(batch)
        eligible, mask, alpha = out["region_eligible"], out["region_attention_mask"], out["region_attention"]
        assert not (mask & ~eligible).any()                       # only observed tokens can enter
        assert torch.equal(mask.any(-1), eligible.any(-1))        # at least one token kept per patient
        assert (alpha[~mask] == 0).all()
        assert torch.allclose(alpha.sum(-1), torch.ones(len(alpha)), atol=1e-5)
        dropped += int((eligible & ~mask).sum())
    assert dropped > 0
    # a withheld token does not influence the prediction: replace the heart crops of every patient
    # whose heart token is withheld under the same random draws
    heart = REGIONS.index("heart")
    for seed in range(100):
        torch.manual_seed(seed)
        out = model(batch)
        withheld = out["region_eligible"][:, heart] & ~out["region_attention_mask"][:, heart]
        if withheld.any():
            break
    assert withheld.any()
    altered = dict(batch)
    for field in ("pet", "ct", "q"):
        key = region_key("heart", field)
        t = batch[key].clone()
        t[withheld] = torch.randn_like(t[withheld]) * 10
        altered[key] = t
    torch.manual_seed(seed)
    out2 = model(altered)
    assert torch.equal(out2["region_attention_mask"], out["region_attention_mask"])
    assert torch.allclose(out["risk"][withheld], out2["risk"][withheld], atol=1e-5)
    assert torch.allclose(out["hazard_logits"][withheld], out2["hazard_logits"][withheld], atol=1e-5)
    # evaluation mode: full mask, deterministic, identical to the model without region dropout
    model.eval()
    reference.eval()
    with torch.no_grad():
        a, b, c = model(batch), model(batch), reference(batch)
    assert torch.equal(a["region_attention_mask"], a["region_eligible"])
    assert torch.equal(a["risk"], b["risk"]) and torch.allclose(a["risk"], c["risk"], atol=1e-6)
    assert torch.allclose(a["region_attention"], c["region_attention"], atol=1e-6)


def test_region_dropout_off_by_default_consumes_no_random_numbers(batch: dict) -> None:
    assert LMDSurvConfig().region_dropout == 0.0
    model = build_model("lmdsurv", SMALL_LMD).train()
    state = torch.get_rng_state()
    out = model(batch)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(out["region_attention_mask"], out["region_eligible"])
    on = build_model("lmdsurv", {**SMALL_LMD, "region_dropout": 0.3}).train()
    on(batch)
    assert not torch.equal(torch.get_rng_state(), state)
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="region_dropout"):
            LMDSurvConfig(region_dropout=bad)


def test_region_token_dropout_rescue_and_rate() -> None:
    model = LMDSurv(LMDSurvConfig(regions=REGIONS, region_dropout=0.3))
    eligible = torch.ones(4000, len(REGIONS), dtype=torch.bool)
    eligible[:, 0] = False                                        # lesion token never observed
    eligible[:5] = False                                          # patients without any token
    eligible[5:10, 1:] = False
    eligible[5:10, 3] = True                                      # a single observed token
    torch.manual_seed(0)
    keep = model._region_token_dropout(eligible)
    assert not (keep & ~eligible).any() and not keep[:5].any()
    assert torch.equal(keep[5:10], eligible[5:10])                # a single token is always kept
    assert keep[5:].any(-1).all()
    full = eligible[10:]
    rate = 1.0 - keep[10:][full].float().mean().item()
    assert rate == pytest.approx(0.3, abs=0.02)                   # rescue changes the rate by ~0.3^6
    # with an extreme rate almost every patient keeps exactly one token, chosen uniformly
    extreme = LMDSurv(LMDSurvConfig(regions=REGIONS, region_dropout=0.999))
    keep = extreme._region_token_dropout(eligible[10:])
    assert keep.any(-1).all() and keep.sum(-1).float().mean() < 1.05
    freq = keep[:, 1:].float().mean(0) / keep[:, 1:].float().mean(0).sum()
    assert torch.allclose(freq, torch.full_like(freq, 1.0 / 6), atol=0.03)


# ---------------------------------------------------------------------------- model factory
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_registry_forward_backward_cpu(batch: dict, name: str) -> None:
    model = build_model(name, {"n_intervals": 12})
    out = model(batch)
    loss = compute_objective(out, batch, model.objective, LossConfig())
    loss.total.backward()
    assert math.isfinite(loss.total.item())
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    risk = risk_from_outputs(out)
    assert risk.shape == (6,) and torch.isfinite(risk).all()
    surv = survival_from_outputs(out)
    if surv is not None:
        assert surv.shape == (6, 12)


def test_registry_unknown_name() -> None:
    with pytest.raises(KeyError):
        build_model("transformer")


def _reference_dt_nll(logits: torch.Tensor, interval: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    h = torch.sigmoid(logits)
    total = 0.0
    for i in range(len(event)):
        k = int(interval[i])
        ll = torch.log(1 - h[i, :k]).sum()
        ll = ll + (torch.log(h[i, k]) if event[i] else torch.log(1 - h[i, k]))
        total = total - ll
    return total / len(event)


def test_discrete_time_nll_matches_reference() -> None:
    torch.manual_seed(0)
    logits = torch.randn(7, 5, dtype=torch.float64)
    interval = torch.tensor([0, 1, 4, 2, 3, 0, 4])
    event = torch.tensor([1, 0, 1, 0, 1, 0, 0], dtype=torch.float64)
    got = discrete_time_nll(logits, interval, event)
    assert float(got) == pytest.approx(float(_reference_dt_nll(logits, interval, event)), rel=1e-5)
    w = torch.full((7,), 2.0)
    assert float(discrete_time_nll(logits, interval, event, w)) == pytest.approx(2 * float(got), rel=1e-5)


def test_survival_conversions() -> None:
    logits = torch.zeros(1, 3)
    assert torch.allclose(hazards_to_survival(logits), torch.tensor([[0.5, 0.25, 0.125]]))
def _reference_cox(risk, start, stop, event):
    total, n = 0.0, 0
    for i in range(len(risk)):
        if not event[i]:
            continue
        at = [j for j in range(len(risk)) if start[j] < stop[i] <= stop[j]]
        total -= risk[i] - math.log(sum(math.exp(risk[j]) for j in at))
        n += 1
    return total / n


def test_left_truncated_cox_matches_reference() -> None:
    torch.manual_seed(1)
    risk = torch.randn(8, dtype=torch.float64)
    entry = torch.tensor([100., 120., 90., 200., 150., 110., 130., 300.], dtype=torch.float64)
    residual = torch.tensor([50., 30., 200., 10., 80., 30., 400., 20.], dtype=torch.float64)
    event = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.float64)
    got = left_truncated_cox_nll(risk, residual, event, entry)
    ref = _reference_cox(risk.tolist(), entry.tolist(), (entry + residual).tolist(), event.tolist())
    assert float(got) == pytest.approx(ref, rel=1e-6)
    # without delayed entry and with ties, Breslow uses the full risk set for each tied event
    t = torch.tensor([1.0, 1.0, 2.0])
    r = torch.tensor([0.1, 0.2, 0.3])
    e = torch.tensor([1.0, 1.0, 0.0])
    den = math.log(sum(math.exp(x) for x in r.tolist()))
    ref = -((0.1 - den) + (0.2 - den)) / 2
    assert float(cox_partial_nll(r, t, e)) == pytest.approx(ref, rel=1e-6)


def test_cox_without_events_is_zero_and_differentiable() -> None:
    risk = torch.randn(4, requires_grad=True)
    loss = cox_partial_nll(risk, torch.arange(4.0) + 1, torch.zeros(4))
    loss.backward()
    assert loss.item() == 0.0 and risk.grad is not None


def test_masked_mse() -> None:
    pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tgt = torch.tensor([[0.0, 2.0], [float("nan"), 0.0]])
    mask = torch.tensor([[True, True], [False, True]])
    assert float(masked_mse(pred, tgt, mask)) == pytest.approx((1 + 0 + 16) / 3)
    assert float(masked_mse(pred, tgt, torch.zeros_like(mask))) == 0.0


def test_composite_objective_terms(batch: dict) -> None:
    model = LMDSurv()
    out = model(batch)
    res = compute_objective(out, batch, "discrete_time",
                            LossConfig(lambda_cox=0.5, lambda_aux=0.2, lambda_wd=1e-4, ipcw=True), model=model)
    assert set(res.terms) == {"dt_nll", "cox", "aux", "l2"}
    expected = res.terms["dt_nll"] + 0.5 * res.terms["cox"] + 0.2 * res.terms["aux"] + 1e-4 * res.terms["l2"]
    assert res.total.item() == pytest.approx(expected, rel=1e-4)
    with pytest.raises(ValueError):
        compute_objective(out, batch, "unknown")


def test_attention_entropy_deficit_known_values() -> None:
    alpha = torch.tensor([
        [0.5, 0.5, 0.0, 0.0],        # uniform over two observed tokens: no deficit
        [0.7, 0.2, 0.1, 0.0],        # three observed tokens
        [1.0, 0.0, 0.0, 0.0],        # collapsed onto one of four tokens: deficit log(4)
        [0.0, 0.0, 0.0, 0.0],        # no observed token: excluded from the mean
        [0.0, 0.0, 1.0, 0.0],        # single token: no deficit
    ])
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=torch.bool)
    h = -(0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1))
    expected = (0.0 + (math.log(3) - h) + math.log(4) + 0.0) / 4
    assert float(attention_entropy_deficit(alpha, mask)) == pytest.approx(expected, rel=1e-6)
    assert float(attention_entropy_deficit(alpha[:1], mask[:1])) == pytest.approx(0.0, abs=1e-7)
    assert float(attention_entropy_deficit(alpha[2:3], mask[2:3])) == pytest.approx(math.log(4), rel=1e-6)
    assert float(attention_entropy_deficit(alpha[3:4], mask[3:4])) == 0.0
    # finite gradients through a masked softmax, including (near-)collapsed rows and empty rows
    from lmdsurv.models.encoders import masked_softmax

    logits = torch.tensor([[0.0, 0.0, 5.0, 0.0], [200.0, -200.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]],
                          requires_grad=True)
    m = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
    loss = attention_entropy_deficit(masked_softmax(logits, m), m)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert (logits.grad[~m] == 0).all() and logits.grad[0].abs().sum() < 1e-6


def test_attention_entropy_term_in_objective(batch: dict) -> None:
    model = LMDSurv()
    out = model(batch)
    base = compute_objective(out, batch, "discrete_time", LossConfig())
    assert "attn_entropy" not in base.terms and LossConfig().lambda_attention_entropy == 0.0
    cfg = LossConfig.from_mapping({"lambda_cox": 0.25, "lambda_aux": 0.5, "lambda_attention_entropy": 0.05})
    res = compute_objective(out, batch, "discrete_time", cfg)
    assert set(res.terms) == {"dt_nll", "cox", "aux", "attn_entropy"}
    deficit = float(attention_entropy_deficit(out["region_attention"], out["region_eligible"]).detach())
    assert res.terms["attn_entropy"] == pytest.approx(deficit, rel=1e-6) and deficit >= -1e-6
    expected = res.terms["dt_nll"] + 0.25 * res.terms["cox"] + 0.5 * res.terms["aux"] + 0.05 * deficit
    assert res.total.item() == pytest.approx(expected, rel=1e-5)
    # the mask actually used by the attention takes precedence over observation
    masked = dict(out)
    masked["region_attention_mask"] = torch.zeros_like(out["region_eligible"])
    assert compute_objective(masked, batch, "discrete_time", cfg).terms["attn_entropy"] == 0.0
    res.total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="lambda_attention_entropy"):
        LossConfig(lambda_attention_entropy=-0.1)


# ---------------------------------------------------------------------------- CUDA bf16
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_registry_cuda_bf16(name: str) -> None:
    device = torch.device("cuda")
    data = make_synthetic_batch(4, device, seed=5)
    model = build_model(name).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(data)
        loss = compute_objective(out, data, model.objective, LossConfig())
    loss.total.backward()
    assert math.isfinite(loss.total.item())
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


# ------------------------------------------------------------- linear biomarker path
TINY_LMD = {"encoder_widths": (8, 16), "encoder_depths": (1, 1)}
TB = REGIONS.index("tumour_burden")


def test_biomarker_skip_fields_match_dataset_layout() -> None:
    from lmdsurv.datasets import LINEAR_FIELDS, Q_FIELDS
    from lmdsurv.models.lmdsurv import SKIP_FIELD_INDEX, SKIP_FIELDS, SKIP_REGION

    assert tuple(Q_FIELDS[SKIP_REGION][i] for i in SKIP_FIELD_INDEX) == SKIP_FIELDS
    assert not set(SKIP_FIELDS) & LINEAR_FIELDS  # all log1p-transformed: zero burden = log1p(0)


def test_biomarker_skip_off_by_default_leaves_model_unchanged(batch: dict) -> None:
    torch.manual_seed(0)
    plain = LMDSurv(TINY_LMD).eval()
    torch.manual_seed(0)
    skip = LMDSurv({**TINY_LMD, "biomarker_skip": True}).eval()
    cfg = LMDSurvConfig()
    assert not cfg.biomarker_skip and not cfg.biomarker_skip_clinical
    assert cfg.biomarker_skip_dropout == 0.0 and cfg.deep_path_scale == 1.0
    assert not any(k.startswith("skip_") for k in plain.state_dict())
    extra = set(skip.state_dict()) - set(plain.state_dict())
    assert extra == {"skip_absent_value", "skip_mean", "skip_sd", "skip_hazard.weight", "skip_cox.weight"}
    assert count_parameters(skip) - count_parameters(plain) == 17 * 12 + 17
    skip.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        a, b = plain(batch), skip(batch)
    # zero-initialised linear path: identical predictions at initialisation
    torch.testing.assert_close(a["hazard_logits"], b["hazard_logits"])
    torch.testing.assert_close(a["risk"], b["risk"])
    assert "biomarker_input" not in a and b["biomarker_input"].shape == (6, 17)


def test_biomarker_skip_features_absent_burden_and_standardisation(batch: dict) -> None:
    model = LMDSurv({**TINY_LMD, "biomarker_skip": True, "biomarker_skip_clinical": True})
    names = model.biomarker_feature_names()
    assert len(names) == model.skip_dim == 17 + 28
    assert names[:5] == ["pre_suvmax", "pre_suvpeak", "pre_suvmean", "pre_mtv_ml", "pre_tlg"]
    assert names[15:17] == ["burden_absent_pre", "burden_absent_post"]
    q_mean, q_sd = [1.0, 1.2, 0.8, 2.0, 3.0, 0.5, 0.0], [0.5, 0.6, 0.4, 1.0, 1.5, 1.0, 1.0]
    raw = model.fit_biomarker_skip(q_mean, q_sd, [batch])
    zero = -torch.tensor(q_mean[:5]) / torch.tensor(q_sd[:5])
    torch.testing.assert_close(model.skip_absent_value, zero)
    q = batch["tumour_burden/q"][..., :5]
    # patient 1: post-treatment scan without residual lesion -> zero-burden values and indicator
    assert raw[1, 16] == 1 and raw[1, 15] == 0 and raw[:, 15].sum() == 0 and raw[:, 16].sum() == 1
    torch.testing.assert_close(raw[1, 5:10], zero)
    torch.testing.assert_close(raw[1, 10:15], zero - q[1, 0])
    torch.testing.assert_close(raw[0, :5], q[0, 0])
    torch.testing.assert_close(raw[0, 10:15], q[0, 1] - q[0, 0])
    missing = batch["clinical_missing"].float()
    torch.testing.assert_close(raw[:, 17 + 14:], missing)
    b = model.biomarker_features(batch)
    spread = raw.std(0, unbiased=False) > 1e-6
    torch.testing.assert_close(b.mean(0), torch.zeros(model.skip_dim), atol=1e-5, rtol=0)
    torch.testing.assert_close(b.std(0, unbiased=False)[spread], torch.ones(int(spread.sum())), atol=1e-4, rtol=0)
    assert torch.all(b[:, ~spread] == 0)  # constant entries (smoking always missing) stay at zero


def test_biomarker_skip_clinical_with_extra_patient_features() -> None:
    """n_clinical > len(CLINICAL_SLOTS) (data.extra_patient_features) sizes the linear path to match b."""
    model = LMDSurv({**TINY_LMD, "biomarker_skip": True, "biomarker_skip_clinical": True, "n_clinical": 20})
    names = model.biomarker_feature_names()
    assert len(names) == model.skip_dim == 17 + 40 and len(set(names)) == len(names)
    assert names[17 + 14] == "clinical_extra0" and names[-1] == "clinical_extra5_missing"


def test_biomarker_skip_enters_hazards_and_risk_linearly(batch: dict) -> None:
    torch.manual_seed(3)
    full = LMDSurv({**TINY_LMD, "biomarker_skip": True}).eval()
    full.fit_biomarker_skip([0.0] * 7, [1.0] * 7, [batch])
    with torch.no_grad():
        full.skip_cox.weight.normal_()
        full.skip_hazard.weight.normal_()
        out = full(batch)
    b = out["biomarker_input"]
    torch.testing.assert_close(out["skip_risk"], b @ full.skip_cox.weight[0])
    torch.testing.assert_close(out["skip_hazard_logits"], b @ full.skip_hazard.weight.t())
    deep_risk = out["risk"] - out["skip_risk"]
    deep_logits = out["hazard_logits"] - out["skip_hazard_logits"]
    for scale in (0.0, 0.5):
        scaled = LMDSurv({**TINY_LMD, "biomarker_skip": True, "deep_path_scale": scale}).eval()
        scaled.load_state_dict(full.state_dict())
        with torch.no_grad():
            o = scaled(batch)
        torch.testing.assert_close(o["risk"] - o["skip_risk"], scale * deep_risk, atol=1e-5, rtol=1e-4)
        intercept = full.hazard_head.linear.bias
        torch.testing.assert_close(o["hazard_logits"] - o["skip_hazard_logits"] - intercept,
                                   scale * (deep_logits - intercept), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(o["aux"], out["aux"])  # auxiliary head unaffected
    # gradients reach the linear path; dropout on b acts in training mode only
    drop = LMDSurv({**TINY_LMD, "biomarker_skip": True, "biomarker_skip_dropout": 0.5})
    drop.fit_biomarker_skip([0.0] * 7, [1.0] * 7, [batch])
    loss = compute_objective(drop(batch), batch, "discrete_time", LossConfig(lambda_cox=0.5))
    loss.total.backward()
    assert drop.skip_cox.weight.grad.abs().sum() > 0 and drop.skip_hazard.weight.grad.abs().sum() > 0
    with torch.no_grad():
        drop.skip_cox.weight.fill_(1.0)
        assert not torch.equal(drop(batch)["skip_risk"], drop(batch)["skip_risk"])
        drop.eval()
        b_eval = drop(batch)["biomarker_input"]
        torch.testing.assert_close(drop(batch)["skip_risk"], b_eval.sum(-1))


@pytest.mark.parametrize("bad, match", [
    ({"biomarker_skip": True, "regions": ("lesion", "thorax")}, "tumour_burden"),
    ({"biomarker_skip": True, "visits": "post"}, "visits"),
    ({"biomarker_skip_clinical": True}, "require biomarker_skip"),
    ({"biomarker_skip": True, "biomarker_skip_dropout": 1.0}, "biomarker_skip_dropout"),
    ({"deep_path_scale": -0.1}, "deep_path_scale"),
    ({"biomarker_skip": "yes"}, "true or false"),
])
def test_biomarker_skip_rejects_bad_config(bad: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LMDSurvConfig(**bad)


# ------------------------------------------------------------- fixed-horizon loss
def test_horizon_bce_known_values() -> None:
    from lmdsurv.models.losses import horizon_bce

    surv = torch.tensor([[0.9, 0.6, 0.3], [0.8, 0.7, 0.5], [0.95, 0.9, 0.85]], requires_grad=True)
    # horizons at cut points c_1 and halfway between c_2 and c_3
    interp = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])
    status = torch.tensor([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    weight = torch.tensor([[2.0, 1.0], [1.0, 0.0], [1.0, 3.0]])
    loss = horizon_bce(surv, status, weight, interp)
    m1 = 1 - torch.tensor([0.9, 0.8, 0.95])
    m2 = 1 - torch.tensor([0.45, 0.6, 0.875])
    bce1 = -(torch.tensor([1.0, 0, 0]) * m1.log() + torch.tensor([0.0, 1, 1]) * (1 - m1).log())
    bce2 = -(torch.tensor([1.0, 1, 0]) * m2.log() + torch.tensor([0.0, 0, 1]) * (1 - m2).log())
    expected = (bce1 * torch.tensor([2.0, 1, 1])).sum() / 4 + (bce2 * torch.tensor([1.0, 0, 3])).sum() / 4
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    # per-patient interpolation weights give the same value
    same = horizon_bce(surv, status, weight, interp.expand(3, -1, -1))
    assert same.item() == pytest.approx(loss.item(), rel=1e-6)
    loss.backward()
    assert torch.isfinite(surv.grad).all() and surv.grad.abs().sum() > 0
    # no weighted patient at a horizon: that horizon contributes zero (still differentiable)
    empty = horizon_bce(surv, status, torch.zeros_like(weight), interp)
    assert empty.item() == 0.0 and empty.requires_grad


def test_horizon_term_in_objective(batch: dict) -> None:
    cfg = LossConfig(lambda_cox=0.25, lambda_aux=0.5, lambda_horizon=0.3)
    assert LossConfig().lambda_horizon == 0.0 and LossConfig().horizon_days == (365.25, 730.5)
    assert LossConfig.from_mapping({"horizon_days": [365.25]}).horizon_days == (365.25,)
    model = LMDSurv(TINY_LMD)
    out = model(batch)
    with pytest.raises(KeyError, match="horizon"):
        compute_objective(out, batch, "discrete_time", cfg)
    b = len(batch["dt"])
    k = out["hazard_logits"].shape[1]
    interp = torch.zeros(2, k + 1)
    interp[0, 4], interp[1, 8] = 1.0, 1.0
    data = dict(batch, horizon_status=(batch["time"].unsqueeze(1) < torch.tensor([365.25, 730.5])).float(),
                horizon_weight=torch.ones(b, 2), horizon_interp=interp.expand(b, -1, -1))
    res = compute_objective(out, data, "discrete_time", cfg)
    expected = res.terms["dt_nll"] + 0.25 * res.terms["cox"] + 0.5 * res.terms["aux"] + 0.3 * res.terms["horizon"]
    assert res.total.item() == pytest.approx(expected, rel=1e-5) and res.terms["horizon"] > 0
    assert "horizon" not in compute_objective(out, data, "discrete_time", LossConfig()).terms
    for bad in ({"lambda_horizon": -1.0}, {"horizon_days": []}, {"horizon_days": [365.0, 365.0]},
                {"horizon_days": [0.0]}):
        with pytest.raises(ValueError):
            LossConfig(**bad)
