"""Reduced plan §5.5 simulation (the full run is scripts/sim_branching.py; results in notes/branching-sim.md)."""
import numpy as np
import pytest

from atp.analysis import branching as br
from atp.analysis import branching_sim as sim
from atp.analysis.branching_sim import SCENARIOS, run

BY_NAME = {s.name.split(":")[0]: s for s in SCENARIOS}


@pytest.fixture(scope="module")
def results():
    return {name: run(sc, n_states=100, n_sims=150, n_boot=400, seed=7) for name, sc in BY_NAME.items()}


def test_v_estimator_is_unbiased_and_the_naive_one_is_not(results):
    for r in results.values():
        assert abs(r["V_bias"]) < 0.012, r["scenario"]
    assert results["null"]["V_naive_bias"] > 0.03
    assert results["uniform p"]["V_naive_bias"] > 0.02


def test_v_ci_coverage_is_near_nominal_with_100_states(results):
    for r in results.values():
        assert r["V_coverage"] > 0.85, r["scenario"]


def test_mixed_share_matches_its_expectation(results):
    for r in results.values():
        assert r["mixed_mean"] == pytest.approx(r["mixed_expected"], abs=0.015), r["scenario"]


def test_loo_ceiling_never_exceeds_the_true_p_auc_by_much(results):
    for r in results.values():
        assert r["ceiling_mean"] <= r["truep_auc_mean"] + 0.005, r["scenario"]


def test_within_state_auc_is_unbiased_and_sanity_identities_always_hold(results):
    for r in results.values():
        assert abs(r["ws_bias"]) < 0.02, r["scenario"]
        assert r["state_only_always_half"] and r["oracle_always_one"] and r["loo_always_zero"]
    for name in ("null", "uniform p", "low rate, weak state effect"):
        assert results[name]["ws_coverage"] > 0.88, name


def test_vectorised_pair_counts_match_within_state_parts():
    rng = np.random.default_rng(3)
    y = rng.random((40, 20)) < 0.3
    keep = rng.random((40, 20)) > 0.1
    score = np.round(rng.normal(size=(40, 20)) + y, 1)
    wins, pairs = sim._pair_parts(y, keep, score)
    states = [br.State(i, y[i][keep[i]].astype(int), score[i][keep[i]]) for i in range(40)]
    w_ref, p_ref = br.within_state_parts(states)
    assert np.allclose(wins, w_ref) and np.allclose(pairs, p_ref)


def test_task_bootstrap_draws_every_replicate_with_t_tasks():
    c = sim.task_bootstrap_counts(10, 500, np.random.default_rng(1))
    assert c.shape == (500, 10) and (c.sum(axis=1) == 10).all()


def test_task_moments_at_zero_shift_match_the_scenario():
    sc = BY_NAME["Jia-like"]
    tm = sim.TaskMoments(sc, 20, 0.05, m=40_000)
    e_p, e_p2, _, mixed = tm(0.0)[0]
    assert e_p == pytest.approx(sc.mean, abs=0.01)
    assert (e_p2 - e_p ** 2) / (e_p * (1 - e_p)) == pytest.approx(sc.v_true, abs=0.02)
    n = np.random.default_rng(0).binomial(20, 0.95, 4000)
    assert mixed == pytest.approx(sc.expected_mixed(n[n >= 2]), abs=0.01)


def test_states_until_mixed_stops_at_exactly_that_many_mixed():
    y, keep, _ = sim.states_until_mixed(np.random.default_rng(2), BY_NAME["low rate, mostly decided at read time"], 20)
    n, k = keep.sum(axis=1), (y & keep).sum(axis=1)
    mixed = (n >= 2) & (k > 0) & (k < n)
    assert mixed.sum() == 20 and mixed[-1]


def test_delta_for_auc_inverts_the_true_auc():
    for a in (0.5, 0.6, 0.7):
        assert sim._phi(sim.delta_for_auc(a) / np.sqrt(2)) == pytest.approx(a)


def test_clustered_run_without_task_effects_covers_like_the_independent_one():
    r = sim.run_clustered(BY_NAME["uniform p"], sim.CLUSTERINGS[0], n_states=100, n_sims=120, n_boot=300, seed=5)
    assert r["V_pop"] == pytest.approx(BY_NAME["uniform p"].v_true)
    assert r["v_sb_cond"] > 0.85 and r["ws_sb_cond"] > 0.85


def test_noise_spectra_have_mean_variance_one():
    for sp in sim.SPECTRA:
        assert (sim.noise_sd(512, sp) ** 2).mean() == pytest.approx(1.0)
    assert sim.noise_sd(512, "power")[0] > 10 * sim.noise_sd(512, "power")[-1]


def test_mixed_family_returns_exactly_that_many_mixed_states():
    ys, drawn = sim.mixed_family(np.random.default_rng(1), BY_NAME["Jia-like"], 20)
    assert len(ys) == 20 and drawn >= 20
    assert all(0 < y.sum() < y.size for y in ys)


def test_crossfit_recovers_a_strong_signal_and_not_a_null_one():
    sc = BY_NAME["Jia-like"]
    strong = sim.crossfit_sim(3, sc, 20, 0.99, dim=64, n_boot=300)
    for probe in sim.PROBES:
        assert strong[probe]["est"] > 0.85 and strong[probe]["decision"] == br.YES
        assert strong[probe]["lo"] <= strong[probe]["est"] <= strong[probe]["hi"]
    assert strong["lr"]["cos"] > 0.5
    null = sim.crossfit_sim(4, sc, 20, 0.5, dim=64, n_boot=300)
    for probe in sim.PROBES:
        assert abs(null[probe]["est"] - 0.5) < 0.12 and null[probe]["decision"] != br.YES


def test_dual_lr_equals_the_primal_fit():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 600))
    y = (rng.random(120) < 0.3).astype(int)
    x[y == 1, :5] += 0.5
    for c in (0.01, 1.0):
        primal = LogisticRegression(C=c, class_weight="balanced", max_iter=20000, tol=1e-10).fit(x, y).coef_.ravel()
        beta = x.T @ sim._dual_lr(x @ x.T, y, c)
        assert primal @ beta / np.linalg.norm(primal) / np.linalg.norm(beta) > 0.9999
    dom = x.T @ sim._dual_dom(y)
    assert np.allclose(dom, x[y == 1].mean(0) - x[y == 0].mean(0))


def test_deep_family_selects_mixed_states_from_the_first_20_branches_only():
    from atp.analysis import branching as br
    from atp.analysis.branching_sim import SCENARIOS, mixed_family_deep
    rng = np.random.default_rng(3)
    y, keep, drawn = mixed_family_deep(rng, SCENARIOS[0], 15, k_max=60)
    assert y.shape == keep.shape == (15, 60) and drawn >= 15
    n, k = keep[:, :20].sum(1), (y & keep)[:, :20].sum(1)
    assert np.all((n >= br.MIN_BRANCHES) & (k > 0) & (k < n))


def test_dual_wdom_and_pcalr_match_their_primal_forms():
    from atp.analysis.branching_sim import _dual_dom, _dual_lr, _dual_pcalr, _dual_wdom
    rng = np.random.default_rng(4)
    n, d, gamma = 40, 15, 0.3
    x = rng.standard_normal((n, d))
    y = (rng.random(n) < 0.5).astype(int)
    S = x.T @ x / n
    beta = np.linalg.solve((1 - gamma) * S + gamma * np.trace(S) / d * np.eye(d), x.T @ _dual_dom(y))
    assert np.allclose(x.T @ _dual_wdom(x @ x.T, y, gamma, d), beta)
    b_all = x.T @ _dual_pcalr(x @ x.T, y, n_comp=d, c=0.5)
    b_lr = x.T @ _dual_lr(x @ x.T, y, 0.5)
    assert b_all @ b_lr / np.linalg.norm(b_all) / np.linalg.norm(b_lr) > 0.9999
    b_2 = x.T @ _dual_pcalr(x @ x.T, y, n_comp=2)
    top2 = np.linalg.svd(x, full_matrices=False)[2][:2]
    assert np.allclose(top2.T @ (top2 @ b_2), b_2)


def test_planted_gram_update_equals_direct_recompute():
    from atp.analysis.branching_sim import _planted
    rng = np.random.default_rng(5)
    xa, xb = rng.standard_normal((7, 12)), rng.standard_normal((5, 12))
    u = rng.standard_normal(12)
    u /= np.linalg.norm(u)
    ca, cb = rng.standard_normal(7), rng.standard_normal(5)
    direct = (xb + np.outer(cb, u)) @ (xa + np.outer(ca, u)).T
    assert np.allclose(_planted(xb @ xa.T, xb @ u, cb, xa @ u, ca), direct)


def test_probe_study_detects_a_strong_planted_signal_and_reports_every_k():
    from atp.analysis.branching_sim import PROBE_LIST, SCENARIOS, probe_study_sim
    out = probe_study_sim(1, SCENARIOS[1], 20, 0.99, dim=32, n_boot=300, k_list=(20, 40), n_plant=3,
                          plant_auc=0.95)
    for kk in (20, 40):
        for p in PROBE_LIST:
            assert out[kk][p]["decision"] == "YES"
            assert out[kk][p]["plant_rate"] == 1.0
            assert out[kk][p]["plant_cos"] > 0.5
    null = probe_study_sim(2, SCENARIOS[1], 20, 0.5, dim=32, n_boot=300, k_list=(20,), n_plant=3, plant_auc=0.5)
    assert all(null[20][p]["plant_rate"] <= 1 / 3 for p in PROBE_LIST)
