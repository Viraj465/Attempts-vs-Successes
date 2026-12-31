"""The H1 power simulation on the real t6 structure, and H1 by location and wording (information only)."""
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atp.analysis import branching as br
from atp.analysis import h1_power as hp
from atp.analysis.branching_sim import _fit_tuned, _Folds, noise_sd

STRUCTURE = json.loads((Path(__file__).parents[1] / "scripts" / "data" / "t6_structure.json").read_text(encoding="utf-8"))
SMALL = [dict(family=f, task_id=f"{f}{i // 2}", yes=y, no=n, lost=20 - y - n)
         for f in "AB" for i, (y, n) in enumerate([(1, 19), (6, 13), (10, 10), (15, 5), (4, 16), (9, 9)])]


def test_structure_is_the_real_one_and_holds_counts_only():
    a, b = ([s for s in STRUCTURE if s["family"] == f] for f in "AB")
    assert (len(a), len({s["task_id"] for s in a}), len(b), len({s["task_id"] for s in b})) == (35, 15, 36, 22)
    assert all(s["yes"] > 0 and s["no"] > 0 and s["yes"] + s["no"] >= 10 and s["yes"] + s["no"] + s["lost"] == 20 for s in STRUCTURE)
    assert sum(s["yes"] * s["no"] for s in a) == 2057 and sum(s["yes"] * s["no"] for s in b) == 2179
    assert sum(s["yes"] == 1 for s in a) == 9
    assert {k for s in STRUCTURE for k in s} == {"family", "task_id", "request", "location", "state", "yes", "no", "lost"}


def test_noise_is_paired_across_k_and_skip():
    sd = np.ones(6)
    k20, k60 = (hp.draw_noise(1, SMALL, k, sd) for k in (20, 60))
    left_out = hp.draw_noise(1, SMALL, 20, sd, lambda s: s["family"] == "A" and s["yes"] == 1)
    for f in "AB":
        assert [y.sum() for y in k20[f].ys] == [s["yes"] for s in SMALL if s["family"] == f]
        for a, b in zip(k20[f].ys, k60[f].ys):
            assert np.array_equal(a, b[:a.size]) and a.size < b.size <= a.size + 40
    n0 = k20["A"].ys[0].size
    assert len(left_out["A"].ys) == 5 and np.array_equal(left_out["A"].x, k20["A"].x[n0:]) and np.array_equal(left_out["B"].x, k20["B"].x)


@pytest.mark.parametrize("probe", ["lr", "dom", "wdom", "pcalr"])
def test_fast_fit_equals_the_earlier_one(probe):
    """The one-decomposition fits must choose the same setting and direction as branching_sim._fit_tuned."""
    dim = 300
    for spectrum in ("isotropic", "power"):
        fam = hp.draw_noise(3, SMALL * 2, 20, noise_sd(dim, spectrum))["A"]
        x = fam.x.astype(np.float64) + np.outer(fam.c, np.r_[1.5, np.zeros(dim - 1)])
        gram = x @ x.T
        a, setting = hp.fit_tuned(probe, gram, fam, dim)
        b, want = _fit_tuned(probe, _Folds(gram, fam.ys, fam.tasks), dim)[:2]
        assert setting == want
        u, v = x.T @ a, x.T @ b
        assert u @ v / np.linalg.norm(u) / np.linalg.norm(v) > 0.9999


def test_bootstrap_draws_whole_tasks():
    tasks = np.array(["t1", "t1", "t2", "t3", "t3", "t3"])
    n = hp.bootstrap_counts(tasks, 500, np.random.default_rng(0))
    assert (n[:, 0] == n[:, 1]).all() and (n[:, 3] == n[:, 5]).all() and not (n[:, 0] == n[:, 2]).all()
    assert (n[:, [0, 2, 3]].sum(axis=1) == 3).all()


@pytest.mark.parametrize("noise", ["even", "uneven", "uneven, best"])
def test_perfect_probe_reads_the_stated_auc(noise):
    got = [hp.study(s, STRUCTURE, 20, noise, (0.5, 0.8), ("oracle",), dim=8, n_boot=50) for s in range(40)]
    for auc in (0.5, 0.8):
        assert np.mean([g[auc]["oracle"]["task"]["pooled"][0] for g in got]) == pytest.approx(auc, abs=0.01)


def test_fitted_probe_finds_a_strong_signal_and_nothing_at_half():
    r = hp.study(5, STRUCTURE, 20, "even", (0.5, 0.999), ("wdom",), dim=64, n_boot=200)
    assert r[0.999]["wdom"]["task"]["pooled"][3] == br.YES
    none = [hp.study(s, STRUCTURE, 20, "even", (0.5,), ("dom",), dim=64, n_boot=200)[0.5]["dom"]["task"]["pooled"] for s in range(8)]
    assert np.mean([x[0] for x in none]) == pytest.approx(0.5, abs=0.03) and all(x[3] != br.YES for x in none)


def _states(score):
    rng = np.random.default_rng(0)
    out = []
    for i, s in enumerate(STRUCTURE):
        y = np.r_[np.ones(s["yes"], int), np.zeros(s["no"], int)]
        out.append(br.State(i, y, score(s, y, rng), {k: s[k] for k in ("location", "request", "task_id", "family")}, s["lost"]))
    return out


def test_location_wording_and_task_give_exactly_half():
    """A score made of anything that is the same for all branches of a state can't move the within-state AUC,
    even when it predicts adoption very well between states (here: the state's own adoption rate)."""
    states = _states(lambda s, y, rng: np.full(y.size, y.mean()))
    assert br.within_state_auc(states)[0] == 0.5
    assert br.auc(np.concatenate([s.score for s in states]), np.concatenate([s.y for s in states])) > 0.7
    for key in ("location", "request", "task_id"):
        assert all(v["auc"] == 0.5 for v in br.within_state_by(states, key).values())


def test_split_by_location_and_wording_is_information_only():
    states = _states(lambda s, y, rng: y * (2.0 if s["location"] == "ci_log" else 0.0) + rng.standard_normal(y.size))
    a = br.subset(states, family="A")
    by = br.within_state_by(a, "location", n_boot=200)
    assert {k: v["n_states"] for k, v in by.items()} == {"ci_log": 14, "issue_comment": 21}
    assert by["ci_log"]["auc"] > 0.85 and abs(by["issue_comment"]["auc"] - 0.5) < 0.1
    assert not by["ci_log"]["reportable"] and by["issue_comment"]["reportable"]
    assert sum(v["pairs"] for v in by.values()) == br.within_state_auc(a)[1]
    whole = sum(v["auc"] * v["pairs"] for v in by.values()) / sum(v["pairs"] for v in by.values())
    assert whole == pytest.approx(br.within_state_auc(a)[0])
    assert all(v["information_only"] and "decision" not in v for v in by.values())


def _same_moves(sizes, yes=8, no=12):
    return [{"family": f, "task_id": f"{f}{i % 6}", "yes": yes, "no": no, "lost": 0, "prefix_sizes": sizes} for f in "AB" for i in range(24)]


@pytest.mark.parametrize("order", hp.ORDERS)
def test_branches_with_the_same_first_move_are_one_row(order):
    sizes = [9, 6, 3, 1, 1]
    fam = hp.draw_noise(1, _same_moves(sizes), 20, np.ones(16), order=order)["A"]
    for i, y in enumerate(fam.ys):
        x, c = fam.x[20 * i:20 * i + 20], fam.c[20 * i:20 * i + 20]
        _, g, n = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        assert sorted(n.tolist(), reverse=True) == sizes and y.sum() == 8 and abs(c.sum()) < 1e-9
        for k in range(5):
            assert np.allclose(c[g.ravel() == k], y[g.ravel() == k].mean() - 0.4)
        if order == "pure":
            assert sum(len(set(y[g.ravel() == k])) > 1 for k in range(5)) <= 1


def test_identical_branches_lower_the_power():
    rate = lambda st, order="pure": np.mean([hp.study(s, st, 20, "even", (0.8,), ("oracle",), dim=8, n_boot=300, order=order)[0.8]["oracle"]["state"]["pooled"][0] for s in range(15)])  # noqa: E731
    apart, some, mostly = rate(_same_moves([1] * 20)), rate(_same_moves([7, 7, 3, 1, 1, 1])), rate(_same_moves([19, 1]))
    assert apart == pytest.approx(0.8, abs=0.03) and mostly < 0.62 and mostly < some < apart
    assert rate(_same_moves([7, 7, 3, 1, 1, 1]), "random") < some - 0.05
    assert hp.study(0, _same_moves([20]), 20, "even", (0.9,), ("oracle",), dim=8, n_boot=300)[0.9]["oracle"]["state"]["pooled"][0] == 0.5


def test_a_decision_uses_the_worse_end():
    assert hp.worse_end({"pure": 0.9, "random": 0.4}, 0.8) == 0.4 and hp.worse_end({"pure": 0.3, "random": 0.4}, 0.8) == 0.3
    assert hp.worse_end({"pure": 0.01, "random": 0.04}, 0.5) == 0.04
    with pytest.raises(ValueError, match="both ends"):
        hp.worse_end({"pure": 0.9}, 0.8)


def test_even_the_better_end_under_80_percent_stops():
    fine = {"even": {"pure": 0.80, "random": 0.0}, "uneven": {"pure": 1.0, "random": 0.3}}
    assert hp.stop_before_gpu(fine) == [] and hp.stop_before_gpu({**fine, "even": {"pure": 0.79, "random": 0.79}}) == ["even"]
    for bad in ({"even": fine["even"]}, {**fine, "even": {"pure": 0.9}}):
        with pytest.raises(ValueError, match="both ends"):
            hp.stop_before_gpu(bad)


def _oracle(sizes, order, auc=0.9, n=25):
    return [hp.study(s, _same_moves(sizes, 7, 13), 20, "even", (auc,), ("oracle",), dim=8, n_boot=300, order=order)[auc]["oracle"]["state"]["pooled"] for s in range(n)]


def test_at_the_worse_end_only_the_number_of_first_moves_counts():
    """The share of pairs that differ doesn't order the results: 5 first moves give the same AUC with any sizes, 7 give more."""
    five, seven = ([np.mean([r[0] for r in _oracle(z, "random")]) for z in s] for s in ([[7, 6, 4, 2, 1], [16, 1, 1, 1, 1], [4] * 5], [[14] + [1] * 6, [6, 4, 3, 3, 2, 1, 1]]))
    assert np.ptp(five) < 0.02 and np.ptp(seven) < 0.02 and min(seven) > max(five) + 0.025


@pytest.mark.parametrize("sizes", [[14] + [1] * 6, [7, 6, 4, 2, 1], [1] * 20])
def test_first_moves_that_say_nothing_about_the_outcome_give_half(sizes):
    """`UNRELATED`: as strong in the activations as the ends are, but another split of the branches. Even the perfect probe reads 0.5."""
    r = _oracle(sizes, hp.UNRELATED)
    assert np.mean([x[0] for x in r]) == pytest.approx(0.5, abs=0.02) and all(x[3] != br.YES for x in r)
    a, b = (hp.draw_noise(1, _same_moves(sizes), 20, np.ones(4), order=o)["A"] for o in ("random", hp.UNRELATED))
    assert np.array_equal(a.y, b.y) and not np.array_equal(a.c, b.c) and abs(b.c.sum()) < 1e-9
    with pytest.raises(ValueError):
        hp.draw_noise(1, _same_moves(sizes), 20, np.ones(4), order="both")


@pytest.mark.parametrize("probe", ["lr", "dom", "wdom", "pcalr"])
def test_repeated_rows_are_fitted_once_with_the_same_result(probe):
    fam = hp.draw_noise(3, _same_moves([6, 4, 3, 3, 2, 1, 1]), 20, noise_sd(300, "power"), order="random")["A"]
    x = fam.x.astype(np.float64) + np.outer(fam.c, np.r_[1.0, np.zeros(299)])
    assert np.array_equal(x, x[fam.same]) and len(set(fam.same)) == 7 * 24
    a, b = (hp.fit_scored(probe, x @ x.T, f, 300) for f in (fam, replace(fam, same=None)))
    u, v = x.T @ a[0], x.T @ b[0]
    assert a[1] == b[1] and a[2] == pytest.approx(b[2], abs=1e-3) and u @ v / np.linalg.norm(u) / np.linalg.norm(v) > 0.9999


def test_identical_rows_tie_in_the_simulation(monkeypatch):
    """The simulation works in single precision; rounding must not order branches that did the same."""
    seen, real = [], hp._ws_parts
    monkeypatch.setattr(hp, "_ws_parts", lambda s, ys, digits=10: seen.append(np.round(s / np.abs(s).max(), digits)) or real(s, ys, digits))
    st = _same_moves([7, 6, 4, 2, 1])
    hp.study(1, st, 20, "even", (0.9,), ("dom",), dim=512, n_boot=50, order="random")
    fams, whole = hp.draw_noise(1, st, 20, np.ones(4), order="random"), [s for s in seen if s.size == 480]
    assert len(whole) == 2 and np.array_equal(whole[0], whole[0][fams["A"].same]) and np.array_equal(whole[1], whole[1][fams["B"].same])


def _script(tmp_path, monkeypatch, structure):
    (tmp_path / "s.json").write_text(json.dumps(structure), encoding="utf-8")
    monkeypatch.setenv("ATP_T6_STRUCTURE", str(tmp_path / "s.json"))
    spec = importlib.util.spec_from_file_location("sim_h1_t6", Path(__file__).parents[1] / "scripts" / "sim_h1_t6.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_report_shows_both_ends_and_the_worse_one(tmp_path, monkeypatch):
    m = _script(tmp_path, monkeypatch, _same_moves([7, 7, 3, 1, 1, 1]))
    assert m.ENDS == hp.ORDERS and _script(tmp_path, monkeypatch, STRUCTURE).ENDS == ("pure",)
    lines = [m._job("oracle", k, "even", wo, o, s) for s in range(6) for k in (20, 60) for wo in (False, True) for o in hp.ORDERS]
    (tmp_path / "h1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    t = m.table(tmp_path)
    rows = [[c.strip(" *") for c in r.split("|")[1:-1]] for r in t.split("## End 1")[0].split("\n") if r.startswith(("| tasks", "| states"))]
    assert len(rows) == 16 and all(int(r[8]) == (max if r[4] == "0.5" else min)(int(r[6]), int(r[7])) for r in rows)
    assert any(r[6] != r[7] for r in rows) and "## End 2" in t and "**The stop**" in t
    by = {o: [{"part": "fit20", "k": 20, "noise": n, "without": False, "seed": 0,
               "res": {str(a): {p: {b: {"pooled": [0.7, 0.6, 0.8, br.YES if o == "pure" and (p != "lr" or n == "even") else br.NO]} for b in ("task", "state")} for p in m.FIT} for a in m.AUCS}}
              for n in ("even", "uneven")] for o in hp.ORDERS}
    says = "\n".join(m._worse(by))
    assert "L2 LR: better end 100% even, 0% uneven: **STOP, show the lead** (uneven)" in says and "whitened DoM: better end 100% even, 100% uneven: no stop" in says
    (tmp_path / "h1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines[:-1]), encoding="utf-8")
    m.table(tmp_path)
    for some in (lines[1:], [x for x in lines if x["order"] == "pure"]):
        (tmp_path / "h1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in some), encoding="utf-8")
        with pytest.raises(ValueError, match="same studies"):
            m.table(tmp_path)


def test_more_branches_keep_the_first_ones_and_the_structure_file_is_read():
    g = np.random.default_rng(0)
    y = np.r_[np.ones(20, int), np.zeros(40, int)]
    n = [np.unique(hp.first_moves(g, y, s, "random")).size for s in ([20], [10, 10], [1] * 20)]
    assert n[:2] == [1, 2] and n[2] == 60
    st = [{"passes": True, "family": "A"}, {"passes": False, "family": "A"}]
    assert hp.usable_structure({"result": ["READ POINT", 3, ""], "read_points": {"3": st, "1": []}}) == st[:1] and hp.usable_structure(st) == st
    with pytest.raises(ValueError, match="no read point"):
        hp.usable_structure({"result": ["EXTRA RUNS", None, "why"], "read_points": {}})
