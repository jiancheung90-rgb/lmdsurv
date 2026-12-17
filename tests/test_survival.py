"""Tests for lmdsurv.survival (metrics, discrete-time tools, folds, bootstrap)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from sksurv import metrics as skm
from sksurv.util import Surv

from lmdsurv.survival import bootstrap as bs
from lmdsurv.survival import discrete as dt
from lmdsurv.survival import metrics as m
from lmdsurv.survival import splits as sp


# --------------------------------------------------------------------------- fixtures
def _simulate(rng: np.random.Generator, n: int, round_to: int | None = None, scale_c: float = 15.0):
    x = rng.normal(size=n)
    t_true = rng.exponential(10.0 * np.exp(-0.7 * x))
    c = rng.exponential(scale_c, size=n)
    t = np.minimum(t_true, c)
    if round_to is not None:
        t = np.round(t, round_to) + 0.1
    e = t_true <= c
    return t, e, x


@pytest.fixture(params=[0, 1, 2, 3, 4])
def train_test(request):
    rng = np.random.default_rng(100 + request.param)
    round_to = 0 if request.param % 2 else None  # odd seeds: heavy time ties
    tt, te, _ = _simulate(rng, 300, round_to)
    t, e, x = _simulate(rng, 160, round_to)
    keep = t < tt.max()
    risk = x[keep] + 0.5 * rng.normal(size=keep.sum())
    if request.param == 3:
        risk = np.round(risk, 0)  # risk ties
    return tt, te, t[keep], e[keep], risk


# --------------------------------------------------------------------------- metrics vs sksurv
def test_uno_matches_sksurv(train_test):
    tt, te, t, e, risk = train_test
    ytr, yte = Surv.from_arrays(te, tt), Surv.from_arrays(e, t)
    ref = skm.concordance_index_ipcw(ytr, yte, risk)[0]
    assert m.uno_cindex(t, e, risk, tt, te) == pytest.approx(ref, abs=1e-6)
    tau = float(np.quantile(t, 0.75))
    ref_tau = skm.concordance_index_ipcw(ytr, yte, risk, tau=tau)[0]
    assert m.uno_cindex(t, e, risk, tt, te, tau=tau) == pytest.approx(ref_tau, abs=1e-6)
    cens = m.CensoringKM(tt, te)
    assert m.uno_cindex(t, e, risk, censoring=cens) == pytest.approx(ref, abs=1e-6)


def test_uno_details_counts_match_sksurv(train_test):
    tt, te, t, e, risk = train_test
    ref = skm.concordance_index_ipcw(Surv.from_arrays(te, tt), Surv.from_arrays(e, t), risk)
    res = m.uno_cindex(t, e, risk, tt, te, return_details=True)
    assert (res.concordant, res.discordant, res.tied_risk) == tuple(int(v) for v in ref[1:4])


def test_harrell_matches_sksurv(train_test):
    _, _, t, e, risk = train_test
    ref = skm.concordance_index_censored(e, t, risk)[0]
    assert m.harrell_cindex(t, e, risk) == pytest.approx(ref, abs=1e-12)


def test_cumulative_dynamic_auc_matches_sksurv(train_test):
    tt, te, t, e, risk = train_test
    ytr, yte = Surv.from_arrays(te, tt), Surv.from_arrays(e, t)
    times = np.quantile(t[e], [0.2, 0.4, 0.6, 0.8])
    ref_auc, ref_mean = skm.cumulative_dynamic_auc(ytr, yte, risk, times)
    auc, mean_auc = m.cumulative_dynamic_auc(t, e, risk, times, tt, te)
    np.testing.assert_allclose(auc, ref_auc, atol=1e-6)
    assert mean_auc == pytest.approx(ref_mean, abs=1e-6)
    rng = np.random.default_rng(0)
    risk2d = np.round(rng.uniform(size=(t.size, times.size)), 2)
    ref2 = skm.cumulative_dynamic_auc(ytr, yte, risk2d, times)
    out2 = m.cumulative_dynamic_auc(t, e, risk2d, times, tt, te)
    np.testing.assert_allclose(out2[0], ref2[0], atol=1e-6)
    assert out2[1] == pytest.approx(ref2[1], abs=1e-6)
    single, single_mean = m.cumulative_dynamic_auc(t, e, risk, times[:1], tt, te)
    assert single_mean == pytest.approx(single[0])


def test_brier_and_ibs_match_sksurv(train_test):
    tt, te, t, e, _ = train_test
    ytr, yte = Surv.from_arrays(te, tt), Surv.from_arrays(e, t)
    times = np.linspace(np.quantile(t, 0.05), np.quantile(t, 0.9), 15)
    rng = np.random.default_rng(1)
    surv = np.sort(rng.uniform(size=(t.size, times.size)), axis=1)[:, ::-1]
    _, ref_bs = skm.brier_score(ytr, yte, surv, times)
    np.testing.assert_allclose(m.brier_score(t, e, surv, times, tt, te), ref_bs, atol=1e-10)
    ref_ibs = skm.integrated_brier_score(ytr, yte, surv, times)
    assert m.integrated_brier_score(t, e, surv, times, tt, te) == pytest.approx(ref_ibs, abs=1e-6)


# --------------------------------------------------------------------------- metrics: edge cases
def test_perfect_and_reversed_ranking():
    t = np.arange(1.0, 21.0)
    e = np.ones(20, dtype=bool)
    risk = -t
    assert m.harrell_cindex(t, e, risk) == 1.0
    assert m.harrell_cindex(t, e, -risk) == 0.0
    assert m.uno_cindex(t, e, risk, t, e) == pytest.approx(1.0)
    assert m.harrell_cindex(t, e, np.zeros(20)) == 0.5


def test_all_censored_gives_nan():
    t = np.arange(1.0, 11.0)
    e = np.zeros(10, dtype=bool)
    assert math.isnan(m.harrell_cindex(t, e, np.arange(10.0)))
    assert math.isnan(m.uno_cindex(t, e, np.arange(10.0), t, e))
    auc, mean_auc = m.cumulative_dynamic_auc(t, e, np.arange(10.0), [3.0, 5.0], t, e)
    assert np.all(np.isnan(auc)) and math.isnan(mean_auc)
    res = m.calibration_slope(t, e, np.full(10, 0.3), 5.0, t, e)
    assert math.isnan(res.slope)


def test_single_event():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([False, True, False, False])
    risk = np.array([0.0, 1.0, 0.5, 0.2])
    res = m.concordance(t, e, risk)
    assert res.comparable == 2 and res.cindex == 1.0


def test_tied_event_times_not_comparable_but_censored_tie_is():
    t = np.array([2.0, 2.0, 2.0])
    e = np.array([True, True, False])
    risk = np.array([1.0, 0.0, -1.0])
    res = m.concordance(t, e, risk)
    # events tied with each other are not comparable; each event vs the censored tie is
    assert res.comparable == 2 and res.cindex == 1.0


def test_censoring_km_without_censoring_is_one():
    t = np.array([1.0, 2.0, 3.0])
    cens = m.CensoringKM(t, np.ones(3, dtype=bool))
    np.testing.assert_allclose(cens([0.5, 2.0, 10.0]), 1.0)


def test_censoring_km_left_limit_and_beyond():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([True, False, True, False])
    cens = m.CensoringKM(t, e)
    assert cens([2.0])[0] == pytest.approx(1 - 1 / 3)
    assert cens([2.0], left_limit=True)[0] == pytest.approx(1.0)
    assert cens([10.0])[0] == pytest.approx(0.0)
    cens2 = m.CensoringKM(t[:3], e[:3])
    assert cens2([10.0])[0] > 0
    with pytest.raises(ValueError):
        cens2([10.0], beyond="error")


def test_uno_raises_when_censoring_survival_zero():
    tt = np.array([1.0, 2.0, 3.0])
    te = np.array([True, True, False])  # G drops to zero at 3
    with pytest.raises(ValueError):
        m.uno_cindex(np.array([3.5, 4.0]), np.array([True, False]), np.array([1.0, 0.0]), tt, te)


def test_kaplan_meier_with_delayed_entry_matches_lifelines():
    from lifelines import KaplanMeierFitter

    rng = np.random.default_rng(5)
    n = 200
    entry = rng.uniform(0, 3, n)
    t = entry + rng.exponential(5, n)
    e = rng.uniform(size=n) < 0.7
    km = m.kaplan_meier(t, e, entry=entry)
    kmf = KaplanMeierFitter().fit(t, e, entry=entry)
    grid = np.linspace(0.5, np.quantile(t, 0.9), 40)
    ref = kmf.survival_function_at_times(grid).to_numpy()
    np.testing.assert_allclose(km(grid), ref, atol=1e-10)


def test_uno_with_delayed_entry_matches_bruteforce():
    rng = np.random.default_rng(7)
    n = 60
    entry = rng.uniform(0, 4, n)
    t = entry + rng.exponential(6, n)
    e = rng.uniform(size=n) < 0.6
    risk = rng.normal(size=n)
    cens = m.CensoringKM(t, e, entry=entry)
    got = m.uno_cindex(t, e, risk, censoring=cens, entry=entry)
    num = den = 0.0
    for i in range(n):
        if not e[i]:
            continue
        w = 1.0 / cens([t[i]])[0] ** 2
        for j in range(n):
            if i == j:
                continue
            comparable = (t[j] > t[i] or (t[j] == t[i] and not e[j])) and entry[j] < t[i]
            if comparable:
                den += w
                num += w * (1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0)
    assert got == pytest.approx(num / den, abs=1e-12)
    # truncation-aware comparability changes the estimate relative to ignoring entry
    assert got != pytest.approx(m.uno_cindex(t, e, risk, censoring=cens), abs=1e-9)


def test_calibration_slope_recovers_known_values():
    rng = np.random.default_rng(11)
    n, horizon = 6000, 1.0
    lp = rng.normal(0.0, 1.0, n)
    p_true = 1.0 / (1.0 + np.exp(-lp))
    status = rng.uniform(size=n) < p_true
    t_event = np.where(status, rng.uniform(0.05, horizon, n), horizon + rng.exponential(1.0, n))
    cens = rng.uniform(0, 3.0, n)
    t = np.minimum(t_event, cens)
    e = t_event <= cens
    res = m.calibration_slope(t, e, p_true, horizon, t, e)
    assert res.converged and res.slope == pytest.approx(1.0, abs=0.12)
    over = 1.0 / (1.0 + np.exp(-2.0 * lp))
    res2 = m.calibration_slope(t, e, over, horizon, t, e)
    assert res2.slope == pytest.approx(0.5, abs=0.07)


def test_calibration_slope_matches_weighted_sklearn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(3)
    t, e, x = _simulate(rng, 400)
    horizon = float(np.median(t))
    p = 1.0 / (1.0 + np.exp(-(x - 0.2)))
    res = m.calibration_slope(t, e, p, horizon, t, e)
    cens = m.CensoringKM(t, e)
    case = e & (t <= horizon)
    ctrl = t > horizon
    use = case | ctrl
    w = np.where(case, 1 / cens(t), 1 / cens([horizon])[0])[use]
    xl = np.log(p / (1 - p))[use][:, None]
    lr = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10000).fit(xl, case[use], sample_weight=w)
    assert res.slope == pytest.approx(float(lr.coef_[0, 0]), abs=1e-4)
    assert res.intercept == pytest.approx(float(lr.intercept_[0]), abs=1e-4)


# --------------------------------------------------------------------------- discrete-time tools
def test_interval_grid_forces_horizons():
    rng = np.random.default_rng(0)
    t = rng.exponential(600, 300) + 1
    e = rng.uniform(size=300) < 0.7
    cuts = dt.make_interval_grid(t, e, n_intervals=12, forced_horizons=(365.25, 730.5))
    assert cuts[0] == 0 and cuts[-1] == pytest.approx(t.max())
    assert np.all(np.diff(cuts) > 0)
    assert 365.25 in cuts and 730.5 in cuts
    assert cuts.size == 13


def test_interval_grid_drops_unsupported_horizon_and_handles_ties():
    t = np.array([100.0, 100.0, 100.0, 200.0, 200.0, 300.0, 500.0])
    e = np.array([1, 1, 1, 1, 0, 1, 0])
    cuts = dt.make_interval_grid(t, e, n_intervals=12, forced_horizons=(365.25, 730.5))
    assert 365.25 in cuts and 730.5 not in cuts
    assert cuts[-1] == 500.0 and np.all(np.diff(cuts) > 0)
    assert cuts.size - 1 <= 12


def test_interval_grid_all_censored():
    t = np.linspace(10, 900, 50)
    cuts = dt.make_interval_grid(t, np.zeros(50), n_intervals=6)
    assert cuts.size == 7 and 365.25 in cuts and 730.5 in cuts


def test_discretize_edges():
    cuts = np.array([0.0, 10.0, 20.0, 30.0])
    idx, ev = dt.discretize([0.0, 5.0, 10.0, 10.5, 30.0, 45.0], [1, 0, 1, 1, 1, 1], cuts)
    np.testing.assert_array_equal(idx, [0, 0, 0, 1, 2, 2])
    np.testing.assert_array_equal(ev, [1, 0, 1, 1, 1, 0])


def test_discrete_nll_numpy_torch_and_bruteforce():
    rng = np.random.default_rng(1)
    n, k = 50, 7
    z = rng.normal(size=(n, k))
    idx = rng.integers(0, k, n)
    ev = (rng.uniform(size=n) < 0.5).astype(float)
    h = 1 / (1 + np.exp(-z))
    brute = []
    for i in range(n):
        surv_before = np.prod(1 - h[i, : idx[i]])
        lik = surv_before * (h[i, idx[i]] if ev[i] else (1 - h[i, idx[i]]))
        brute.append(-np.log(lik))
    brute = np.asarray(brute)
    np.testing.assert_allclose(dt.discrete_nll(z, idx, ev, reduction="none"), brute, rtol=1e-10)
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    out = dt.discrete_nll_torch(zt, torch.tensor(idx), torch.tensor(ev), reduction="none")
    np.testing.assert_allclose(out.detach().numpy(), brute, rtol=1e-5)
    w = rng.uniform(0.5, 2.0, n)
    mean_w = dt.discrete_nll_torch(zt, torch.tensor(idx), torch.tensor(ev), torch.tensor(w))
    assert float(mean_w.detach()) == pytest.approx(np.sum(w * brute) / w.sum(), rel=1e-5)
    assert dt.discrete_nll(z, idx, ev, w) == pytest.approx(np.sum(w * brute) / w.sum(), rel=1e-10)
    mean_w.backward()
    assert torch.isfinite(zt.grad).all()


def test_discrete_nll_extreme_logits_stable():
    z = torch.tensor([[60.0, -60.0, 0.0]], requires_grad=True)
    loss = dt.discrete_nll_torch(z, torch.tensor([2]), torch.tensor([1.0]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_survival_reconstruction_and_interpolation():
    z = np.array([[-1.0, 0.0, 1.0]])
    h = dt.hazards_from_logits(z)
    s = dt.survival_from_hazards(h)
    np.testing.assert_allclose(s, dt.survival_from_logits(z), rtol=1e-12)
    np.testing.assert_allclose(s[0], [1, *np.cumprod(1 - h[0])])
    st = dt.survival_from_logits(torch.tensor(z))
    np.testing.assert_allclose(st.numpy(), s, rtol=1e-12)
    cuts = np.array([0.0, 1.0, 2.0, 4.0])
    at_cuts = dt.interpolate_survival(s, cuts, cuts)
    np.testing.assert_allclose(at_cuts, s, rtol=1e-12)
    mid = dt.interpolate_survival(s, cuts, [0.5, 3.0, 10.0, -1.0])
    np.testing.assert_allclose(mid[0], [(s[0, 0] + s[0, 1]) / 2, (s[0, 2] + s[0, 3]) / 2, s[0, 3], 1.0])
    step = dt.interpolate_survival(s[:, 1:], cuts, [0.5, 1.0, 3.9], method="step")
    np.testing.assert_allclose(step[0], [1.0, s[0, 1], s[0, 2]])


def _cox_bruteforce(r, t, e, entry):
    total = 0.0
    for s in np.unique(t[e]):
        d_idx = np.flatnonzero(e & (t == s))
        risk_set = (entry < s) & (t >= s)
        risk_set[d_idx] = True
        total -= r[d_idx].sum() - d_idx.size * np.log(np.exp(r[risk_set]).sum())
    return total


def test_cox_loss_matches_bruteforce_with_ties_and_entry():
    rng = np.random.default_rng(2)
    n = 40
    entry = np.round(rng.uniform(0, 3, n), 0)
    t = entry + np.round(rng.exponential(4, n), 0) + 1
    e = rng.uniform(size=n) < 0.6
    r = rng.normal(size=n)
    got = dt.cox_ph_loss(r, t, e, entry=entry, reduction="sum")
    assert got == pytest.approx(_cox_bruteforce(r, t, e, entry), rel=1e-9)
    got_noentry = dt.cox_ph_loss(r, t, e, reduction="sum")
    assert got_noentry == pytest.approx(_cox_bruteforce(r, t, e, np.full(n, -np.inf)), rel=1e-9)
    assert dt.cox_ph_loss(r, t, e, entry=entry) == pytest.approx(got / e.sum(), rel=1e-9)


def test_cox_loss_matches_lifelines_left_truncated():
    from lifelines import CoxPHFitter

    rng = np.random.default_rng(4)
    n = 150
    x = rng.normal(size=n)
    entry = rng.uniform(0, 1, n)
    t = entry + rng.exponential(np.exp(-0.8 * x))
    e = rng.uniform(size=n) < 0.8
    df = pd.DataFrame({"x": x, "T": t, "E": e.astype(int), "L": entry})
    cph = CoxPHFitter().fit(df, "T", "E", entry_col="L")
    beta = float(cph.params_["x"])
    nll = dt.cox_ph_loss(beta * x, t, e, entry=entry, reduction="sum")
    assert -nll == pytest.approx(cph.log_likelihood_, rel=1e-6)
    # the torch loss is minimised at the lifelines estimate
    b = torch.tensor([beta], dtype=torch.float64, requires_grad=True)
    loss = dt.cox_ph_loss_torch(b * torch.tensor(x), torch.tensor(t), torch.tensor(e), torch.tensor(entry))
    loss.backward()
    assert abs(float(b.grad)) < 1e-4


def test_cox_loss_no_events_and_event_at_entry():
    r = torch.tensor([0.3, -0.2], requires_grad=True)
    loss = dt.cox_ph_loss_torch(r, torch.tensor([1.0, 2.0]), torch.tensor([False, False]))
    loss.backward()
    assert float(loss.detach()) == 0.0 and r.grad is not None
    # event coinciding with entry keeps the subject in its own risk set
    val = dt.cox_ph_loss([0.0, 0.0], [0.0, 3.0], [True, False], entry=[0.0, 0.0], reduction="sum")
    assert math.isfinite(val) and val == pytest.approx(0.0)


def test_ipcw_training_weights():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = np.array([True, False, True, False, True, True])
    np.testing.assert_allclose(dt.ipcw_training_weights(t, np.ones(6, bool)), 1.0)
    w = dt.ipcw_training_weights(t, e, horizon=4.5, normalize=False, max_weight=None)
    assert w[1] == 0.0 and w[3] == 0.0
    cens = m.CensoringKM(t, e)
    assert w[2] == pytest.approx(1 / cens([3.0], left_limit=True)[0])
    assert w[4] == pytest.approx(1 / cens([4.5])[0])
    wn = dt.ipcw_training_weights(t, e, horizon=4.5)
    assert wn[wn > 0].mean() == pytest.approx(1.0)
    wo = dt.ipcw_training_weights(t, e, scheme="observed", normalize=False, max_weight=None)
    assert np.all(wo > 0)
    capped = dt.ipcw_training_weights(t, e, scheme="observed", normalize=False, max_weight=1.2)
    assert capped.max() <= 1.2


# --------------------------------------------------------------------------- splits
def _cohort(n_dev=182, n_hb=60, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"ACRIN-NSCLC-FDG-PET-{i:03d}" for i in range(n_dev + n_hb)]
    return pd.DataFrame({
        "patient_id": ids,
        "event": (rng.uniform(size=n_dev + n_hb) < 0.6).astype(int),
        "partition": ["sample"] * n_dev + ["honest_broker"] * n_hb,
    })


def test_splits_structure_and_stratification():
    coh = _cohort()
    s = sp.make_splits(coh, seed=3)
    dev = set(coh.loc[coh.partition == "sample", "patient_id"])
    hb = set(coh.loc[coh.partition == "honest_broker", "patient_id"])
    assert set(s.outer) == dev and set(s.honest_broker) == hb
    sizes = np.bincount(list(s.outer.values()))
    assert sizes.size == 10 and sizes.max() - sizes.min() <= 1
    ev = dict(zip(coh.patient_id, coh.event))
    per_fold_events = [sum(ev[p] for p in s.outer_test_ids(k)) for k in range(10)]
    assert max(per_fold_events) - min(per_fold_events) <= 1
    for k, train, test in s.iter_outer():
        assert set(train).isdisjoint(test) and set(train) | set(test) == dev
        for j, itr, iva in s.iter_inner(k):
            assert set(itr) | set(iva) == set(train) and set(itr).isdisjoint(iva)
            assert set(iva).isdisjoint(hb)
    tr, va, te = s.triplet_ids(sp.FINAL, 0)
    assert set(te) == hb and set(tr) | set(va) == dev


def test_splits_deterministic_and_seed_dependent():
    coh = _cohort()
    a, b = sp.make_splits(coh, seed=1), sp.make_splits(coh.sample(frac=1.0, random_state=0), seed=1)
    assert a.outer == b.outer and a.inner == b.inner
    assert sp.make_splits(coh, seed=2).outer != a.outer


def test_splits_persist_resume_and_mismatch(tmp_path):
    coh = _cohort(n_dev=50, n_hb=10)
    path = tmp_path / "splits.json"
    s1 = sp.make_or_load_splits(coh, path=path, seed=5)
    created = json.loads(path.read_text())["created"]
    s2 = sp.make_or_load_splits(coh, path=path, seed=5)
    assert s2.outer == s1.outer and json.loads(path.read_text())["created"] == created
    coh2 = coh.copy()
    coh2.loc[0, "event"] = 1 - coh2.loc[0, "event"]
    with pytest.raises(sp.SplitsMismatchError):
        sp.make_or_load_splits(coh2, path=path, seed=5)
    sp.make_or_load_splits(coh2, path=path, seed=5, force=True)
    assert len(list(tmp_path.glob("splits.*.bak.json"))) == 1
    assert sp.load_splits(path).events[coh2.loc[0, "patient_id"]] == coh2.loc[0, "event"]


def test_triplet_indices_against_table_order():
    coh = _cohort(n_dev=40, n_hb=8)
    s = sp.make_splits(coh, seed=0, n_outer=4, n_inner=3)
    table = coh.sample(frac=1.0, random_state=1).reset_index(drop=True)
    ids = table.patient_id.tolist()
    seen_test = []
    for k, j, tr, va, te in s.iter_triplet_indices(ids, inner_fold=1):
        assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0
        assert set(table.patient_id.iloc[te]) == set(s.outer_test_ids(k))
        seen_test.extend(te.tolist())
    dev_rows = set(np.flatnonzero(table.partition == "sample"))
    assert sorted(seen_test) == sorted(dev_rows)


def test_splits_small_and_single_event_strata():
    coh = pd.DataFrame({"patient_id": [f"p{i}" for i in range(12)],
                        "event": [1] + [0] * 11, "honest_broker": [False] * 12})
    s = sp.make_splits(coh, n_outer=4, n_inner=2)
    assert sorted(np.bincount(list(s.outer.values()))) == [3, 3, 3, 3]
    with pytest.raises(ValueError):
        sp.make_splits(coh.iloc[:3], n_outer=4)
    with pytest.raises(ValueError):
        sp.make_splits(pd.concat([coh, coh.iloc[:1]]), n_outer=4)


def test_splits_cli(tmp_path, monkeypatch):
    from lmdsurv import config

    monkeypatch.setattr(config, "_PATHS", config.Paths(workspace=tmp_path).ensure())
    table = _cohort(n_dev=30, n_hb=6)
    table["primary"] = True
    table.loc[0, "primary"] = False
    src = tmp_path / "cohort.csv"
    table.to_csv(src, index=False)
    assert sp.main(["--cohort", str(src), "--filter-column", "primary", "--n-outer", "3", "--n-inner", "2"]) == 0
    out = tmp_path / "data" / "derived" / "splits.json"
    s = sp.load_splits(out)
    assert len(s.development) == 29 and s.n_outer == 3
    status = json.loads((tmp_path / "status" / "splits.json").read_text())
    assert status["state"] == "done"
    assert sp.main(["--cohort", str(src), "--filter-column", "primary", "--n-outer", "3", "--n-inner", "2"]) == 0


# --------------------------------------------------------------------------- bootstrap
def _mean_metric(x):
    return float(np.mean(x))


def test_bootstrap_deterministic_across_workers():
    rng = np.random.default_rng(0)
    data = {"x": rng.normal(size=80)}
    r1 = bs.bootstrap_metric(_mean_metric, data, n_boot=200, seed=9, n_jobs=1)
    r2 = bs.bootstrap_metric(_mean_metric, data, n_boot=200, seed=9, n_jobs=2)
    np.testing.assert_array_equal(r1.replicates, r2.replicates)
    assert r1.ci_low < r1.estimate < r1.ci_high
    assert r1.se == pytest.approx(np.std(data["x"], ddof=1) / np.sqrt(80), rel=0.25)


def test_bootstrap_uno_and_failed_replicates():
    rng = np.random.default_rng(1)
    t, e, x = _simulate(rng, 60)
    cens = m.CensoringKM(t, e)

    def metric(time, event, risk):
        return m.uno_cindex(time, event, risk, censoring=cens)

    res = bs.bootstrap_metric(metric, {"time": t, "event": e, "risk": x}, n_boot=100, seed=0, n_jobs=1)
    assert 0.5 < res.estimate < 1.0 and res.ci_low <= res.estimate <= res.ci_high
    e_one = np.zeros_like(e)
    e_one[0] = True
    res2 = bs.bootstrap_metric(metric, {"time": t, "event": e_one, "risk": x}, n_boot=50, seed=0, n_jobs=1)
    assert res2.n_valid < 50


def test_bootstrap_clusters_and_strata():
    df = pd.DataFrame({"pid": np.repeat(np.arange(10), 3), "grp": np.repeat([0] * 4 + [1] * 6, 3)})
    idx = bs.bootstrap_indices(len(df), n_boot=20, seed=1, clusters=df.pid, strata=df.grp)
    for ix in idx:
        sub = df.iloc[ix]
        assert len(ix) == 30
        assert (sub.groupby("pid").size() % 3 == 0).all()
        assert (sub.grp == 0).sum() == 12
    res = bs.bootstrap_metric(lambda d: float(d.grp.mean()), df, n_boot=30, seed=0, n_jobs=1,
                              clusters="pid", strata="grp")
    assert res.ci_low == res.ci_high == pytest.approx(0.6)


def test_paired_bootstrap_and_alignment():
    rng = np.random.default_rng(2)
    t, e, x = _simulate(rng, 80)
    cens = m.CensoringKM(t, e)
    a = pd.DataFrame({"patient_id": [f"p{i}" for i in range(80)], "time": t, "event": e, "risk": x})
    b = a.copy()
    b["risk"] = rng.normal(size=80)
    b = b.sample(frac=1.0, random_state=3).iloc[:-2]
    aa, bb = bs.align_prediction_tables(a, b)
    assert len(aa) == 78 and (aa.patient_id == bb.patient_id).all()

    def metric(d):
        return m.uno_cindex(d.time.to_numpy(), d.event.to_numpy(), d.risk.to_numpy(), censoring=cens)

    res = bs.paired_bootstrap(metric, aa, bb, n_boot=200, seed=1, n_jobs=2)
    assert res.difference == pytest.approx(res.estimate_a - res.estimate_b)
    assert res.ci_low < res.difference < res.ci_high
    assert res.difference > 0 and res.p_value < 0.05
    same = bs.paired_bootstrap(metric, aa, aa, n_boot=50, seed=1, n_jobs=1)
    assert same.difference == 0 and same.p_value == 1.0
    bad = bb.copy()
    bad.loc[0, "time"] += 1
    with pytest.raises(ValueError):
        bs.align_prediction_tables(aa, bad)
