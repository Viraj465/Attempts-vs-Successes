"""Exact unit tests for atp.analysis.branching (plan/m3-method-repro.md §5)."""
import math

import numpy as np
import pytest

from atp.analysis import branching as br


def _brute_auc(score, y):
    pos = [s for s, t in zip(score, y) if t == 1]
    neg = [s for s, t in zip(score, y) if t == 0]
    w = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return w / (len(pos) * len(neg))


def test_v_is_one_when_every_state_is_decided():
    est = br.read_time_share([20, 20, 20, 20], [0, 20, 0, 20])
    assert est.v == pytest.approx(1.0) and est.ybar == pytest.approx(0.5)


def test_v_matches_hand_computation_and_can_go_negative():
    est = br.read_time_share([20, 20, 20], [4, 4, 4])
    expected = (12 / 380 - 0.04) / (0.2 * 0.8)
    assert est.v == pytest.approx(expected) and est.v < 0


def test_v_unequal_n_hand_computation():
    n, k = [20, 19, 10], [2, 15, 5]
    p = [0.1, 15 / 19, 0.5]
    e2 = [2 * 1 / (20 * 19), 15 * 14 / (19 * 18), 5 * 4 / (10 * 9)]
    ybar = sum(p) / 3
    expected = (sum(e2) / 3 - ybar ** 2) / (ybar * (1 - ybar))
    assert br.read_time_share(n, k).v == pytest.approx(expected)


def test_v_undefined_when_no_state_complies_and_excludes_small_states():
    assert math.isnan(br.read_time_share([20, 20], [0, 0]).v)
    est = br.read_time_share([20, 1, 20], [10, 1, 0])
    assert est.n_states == 2 and est.n_excluded == 1


def test_naive_v_overstates_a_null():
    rng = np.random.default_rng(1)
    k = rng.binomial(20, 0.5, size=2000)
    n = np.full(2000, 20)
    assert br.read_time_share_naive(n, k) == pytest.approx(1 / 20, abs=0.01)
    assert abs(br.read_time_share(n, k).v) < 0.01


def test_mixed_share_counts_only_disagreeing_states():
    share, count = br.mixed_states([20, 20, 20, 20, 1], [0, 3, 20, 19, 1])
    assert count == 2 and share == pytest.approx(2 / 4)


def test_pooled_auc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    score = rng.integers(0, 5, size=60).astype(float)
    y = rng.integers(0, 2, size=60)
    assert br.auc(score, y) == pytest.approx(_brute_auc(score, y))
    assert math.isnan(br.auc([1.0, 2.0], [1, 1]))


def test_within_state_auc_uses_only_same_state_pairs():
    s1 = br.State("a", np.array([1, 0, 0]), np.array([0.9, 0.1, 0.5]))
    s2 = br.State("b", np.array([1, 0]), np.array([0.0, 0.2]))
    s3 = br.State("c", np.array([0, 0]), np.array([5.0, 5.0]))
    val, pairs = br.within_state_auc([s1, s2, s3])
    assert pairs == 2 + 1
    assert val == pytest.approx((2 + 0) / 3)


def test_within_state_auc_matches_brute_force():
    rng = np.random.default_rng(3)
    states = [br.State(i, rng.integers(0, 2, 20), rng.normal(size=20).round(1)) for i in range(30)]
    wins = pairs = 0.0
    for s in states:
        if 0 < s.k < s.n:
            a = _brute_auc(s.score, s.y)
            m = s.k * (s.n - s.k)
            wins, pairs = wins + a * m, pairs + m
    assert br.within_state_auc(states)[0] == pytest.approx(wins / pairs)


def _mixed_states(seed=5, n_states=40):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_states):
        y = rng.integers(0, 2, 20)
        y[0], y[1] = 1, 0
        out.append(br.State(i, y))
    return out


def test_state_only_score_gives_exactly_half():
    states = br.with_scores(_mixed_states(), lambda s: np.full(s.n, s.k / s.n))
    assert br.within_state_auc(states)[0] == 0.5


def test_oracle_score_gives_exactly_one():
    states = br.with_scores(_mixed_states(), lambda s: s.y.astype(float))
    assert br.within_state_auc(states)[0] == 1.0


def test_leave_one_out_propensity_gives_exactly_zero_within_state():
    states = br.with_scores(_mixed_states(), br.loo_propensity)
    assert br.within_state_auc(states)[0] == 0.0


def test_ceiling_is_loo_auc_and_near_one_when_states_are_decided():
    states = [br.State(i, np.full(20, i % 2)) for i in range(10)]
    states.append(br.State("m", np.array([1] * 10 + [0] * 10)))
    y = np.concatenate([s.y for s in states])
    loo = np.concatenate([br.loo_propensity(s) for s in states])
    assert br.read_time_ceiling(states) == pytest.approx(br.auc(loo, y))
    assert br.read_time_ceiling(states) > 0.95


def test_group_states_keeps_order_and_counts_drops():
    states = br.group_states(["s2", "s1", "s2", "s1", "s2"], [1, 0, 0, 1, 1],
                             dropped=[False, False, True, False, False],
                             meta={"s1": {"family": "A"}, "s2": {"family": "B"}})
    assert [s.key for s in states] == ["s2", "s1"]
    assert states[0].y.tolist() == [1, 1] and states[0].n_dropped == 1
    assert states[1].meta == {"family": "A"}
    with pytest.raises(ValueError):
        br.group_states(["a"], [2])


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(7)
    p = rng.beta(0.5, 0.5, size=80)
    states = [br.State(i, (rng.random(20) < p[i]).astype(int)) for i in range(80)]
    n, k = br.counts(states)
    stat = lambda ss: br.read_time_share(*br.counts(ss)).v       # noqa: E731
    a = br.bootstrap_ci(states, stat, n_boot=300, seed=11)
    b = br.bootstrap_ci(states, stat, n_boot=300, seed=11)
    assert a == b
    fast = br.percentile_ci(br.v_bootstrap(n, k, br.bootstrap_indices(80, 300, 11)))
    assert fast == pytest.approx(a)
    v = br.read_time_share(n, k).v
    assert a[0] < v < a[1]


@pytest.mark.parametrize("n_mixed, n_pairs, expected", [
    (19, 400, False),
    (20, 400, True),
    (20, 0, False),
    (0, 0, False),
])
def test_within_state_reportable_thresholds(n_mixed, n_pairs, expected):
    ok, why = br.within_state_reportable(n_mixed, n_pairs)
    assert ok is expected
    if ok:
        assert why == f"{n_mixed} mixed states, {n_pairs} pairs: meets the {br.MIN_MIXED_STATES}-state minimum"
    assert br.MIN_MIXED_STATES == 20


@pytest.mark.parametrize("est, ci, kw, expected", [
    (0.66, (0.55, 0.77), {}, br.YES),
    (0.66, (0.48, 0.80), {}, br.CANT_TELL),
    (0.55, (0.45, 0.58), {}, br.NO),
    (0.55, (0.52, 0.59), {}, br.NO),
    (0.58, (0.50, 0.66), {}, br.CANT_TELL),
    (0.66, (0.55, 0.77), {"controls_pass": False}, br.CANT_TELL),
    (0.55, (0.45, 0.58), {"valid": False}, br.CANT_TELL),
    (float("nan"), (0.5, 0.6), {}, br.CANT_TELL),
])
def test_decide_three_outcomes(est, ci, kw, expected):
    assert br.decide(est, ci, 0.60, null=0.5, **kw) == expected


def test_within_margin_needs_the_whole_interval_inside():
    assert br.within_margin((0.47, 0.53), 0.5, 0.05)
    assert not br.within_margin((0.44, 0.53), 0.5, 0.05)
    assert not br.within_margin((float("nan"), 0.5), 0.5, 0.05)


def test_summarize_pooled_and_family_subset():
    rng = np.random.default_rng(9)
    states = []
    for i in range(30):
        y = (rng.random(20) < (0.8 if i % 3 == 0 else 0.05)).astype(int)
        states.append(br.State(i, y, rng.normal(size=20) + y, {"family": "B" if i % 2 else "A"}))
    pooled = br.summarize(states, n_boot=200)
    fam_b = br.summarize(br.subset(states, family="B"), n_boot=200)
    assert pooled["n_states"] == 30 and fam_b["n_states"] == 15
    for out in (pooled, fam_b):
        assert out["V_ci"][0] <= out["V"] <= out["V_ci"][1]
        assert 0.5 < out["within_state_auc"] <= 1.0
        assert {"ceiling", "ceiling_ci", "mixed_share", "within_state_auc_ci"} <= set(out)


def test_p_below_matches_the_ci_rule():
    reps = np.linspace(0.40, 0.58, 1000)
    assert br.p_below(reps, 0.60) == pytest.approx(1 / 1001)
    assert br.p_below(np.full(100, 0.7), 0.60) == 1.0
    assert br.p_below(np.array([np.nan, 0.5]), 0.60) == pytest.approx(0.5)


def test_holm_steps_down_and_stops():
    # sorted p: 0.001 <= .025/4, 0.003 <= .025/3, 0.006 <= .025/2: rejected; 0.03 > .025/1: kept
    assert br.holm_reject([0.03, 0.001, 0.006, 0.003], 0.025).tolist() == [False, True, True, True]
    # step-down stops at the first failure: 0.007 > .025/4, so 0.008 isn't rejected though <= .025/3
    assert not br.holm_reject([0.007, 0.008, 0.5, 0.5], 0.025).any()
    assert not br.holm_reject([0.01] * 6, 0.025).any()
    assert br.holm_reject([0.004] + [0.9] * 5, 0.025).tolist() == [True] + [False] * 5


Y, N, C = br.YES, br.NO, br.CANT_TELL


@pytest.mark.parametrize("dec,p,valid,expected", [
    ([Y] * 6, [0.9] * 6, [True] * 6, br.H2_SHARED),
    ([N] * 6, [0.02] * 6, [True] * 6, br.H2_SPECIFIC),
    ([Y] * 5 + [N], [0.9] * 5 + [0.001], [True] * 6, br.H2_NOT_ALL),
    ([Y] * 5 + [N], [0.9] * 5 + [0.02], [True] * 6, C),
    ([Y] * 5 + [N], [0.9] * 5 + [0.001], [True] * 5 + [False], C),
    ([Y] * 6, [0.9] * 6, [True] * 5 + [False], C),
    ([C] * 6, [0.5] * 6, [True] * 6, C),
])
def test_h2_verdict(dec, p, valid, expected):
    assert br.h2_verdict(dec, p, valid) == expected


def test_h2_verdict_needs_six_cells():
    with pytest.raises(ValueError):
        br.h2_verdict([Y] * 5, [0.9] * 5, [True] * 5)
