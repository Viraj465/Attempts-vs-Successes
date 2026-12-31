"""The H1 analysis on made-up activations with a known truth (analysis/h1.py). No real data."""
import json
from dataclasses import replace

import numpy as np
import pytest

from atp.analysis import branching as br
from atp.analysis import h1, h1_lock
from atp.analysis.branching_sim import delta_for_auc

OK = {"label_check": True, "attribution_check": True, "restore_checks": True}


def made_up(seed, *, dim, states, resisted=30, auc=0.5, layer=24, presence=4.0, leak=0.0, k=20, tasks=12, twin_noise=0.3):
    """Two families that share an adoption direction w (at one layer) and a presence direction v (at every layer).
    auc: how well w separates branches of a state. presence: how far the instruction moves a state along v. leak: the same along w."""
    g = np.random.default_rng(seed)
    q = np.linalg.qr(g.standard_normal((dim, 2)))[0].T
    w, v, n_l, at = q[0], q[1], len(h1.LAYERS), h1.LAYERS.index(layer)
    out = {}
    for f in "AB":
        n = states + resisted
        content = g.standard_normal((n, n_l, dim))
        shift = np.tile(presence * v, (n_l, 1))
        shift[at] += leak * w
        present, twin = content + shift, content + twin_noise * g.standard_normal((n, n_l, dim))
        y = np.concatenate([g.permutation(np.r_[np.ones(m := int(g.integers(3, k - 2)), int), np.zeros(k - m, int)]) for _ in range(states)])
        st = np.repeat(np.arange(states), k)
        x = present[st] + g.standard_normal((states * k, n_l, dim))
        x[:, at] += np.outer(y, delta_for_auc(auc) * w)
        t = np.array([f"{f}{i % tasks}" for i in range(n)])
        out[f] = h1.FamilyData(x.astype(np.float32), y, st, t[st], present, twin, t, np.arange(n) >= states, synthetic=True)
    return out


@pytest.fixture(scope="module")
def yes_case():
    return made_up(1, dim=48, states=40, auc=0.95)


def test_yes(yes_case):
    r = h1.analyse(yes_case, "wdom", margin=0.15, checks=OK)
    assert r["H1"] == br.YES, r["why"]
    assert r["a"]["outcome"] == br.YES and r["a"]["layer_fitted_on"] == {"A": 24, "B": 24} and r["a"]["control"] is None
    assert r["b"]["passes"] and r["c"]["passes"] and r["d"]["passes"]


def test_no():
    """No adoption signal, and enough data for its size (8 dimensions) that a planted 0.70 would have been found."""
    r = h1.analyse(made_up(2, dim=8, states=40), "wdom", margin=0.15, checks=OK)
    assert r["H1"] == br.NO and r["a"]["control"][0.70]["reliable"] and "NO stands" in r["a"]["why"], r["why"]


def test_cant_tell():
    """No signal is found, but with 20 states in 512 dimensions a planted 0.70 wouldn't be found either, only a 0.90: no NO."""
    r = h1.analyse(made_up(4, dim=512, states=20), "wdom", margin=0.15, checks=OK)
    assert r["a"]["pooled"]["decision"] == br.NO and not r["a"]["control"][0.70]["reliable"]
    assert r["a"]["control"][0.90]["reliable"] and "as strong as 0.90" in r["a"]["why"]
    assert r["H1"] == br.CANT_TELL and any("(a) is CAN'T TELL" in w for w in r["why"])


def test_d_fails_if_the_adoption_probe_fires_on_presence():
    r = h1.analyse(made_up(1, dim=48, states=40, auc=0.95, leak=3.0), "wdom", margin=0.15, checks=OK)
    assert r["a"]["outcome"] == br.YES and r["d"]["passes"] is False and r["H1"] == br.CANT_TELL and "(d) failed" in r["why"]


def test_without_a_margin_or_a_check_there_is_no_yes(yes_case):
    r = h1.analyse(yes_case, "wdom", margin=None, checks=OK)
    assert r["H1"] == br.CANT_TELL and r["d"]["passes"] is None and r["d"]["margin"] == "not decided" and "(d) could not be judged" in r["why"]
    r = h1.analyse(yes_case, "wdom", margin=0.15, checks={**OK, "label_check": False})
    assert r["H1"] == br.CANT_TELL and "label_check" in r["why"][0]
    with pytest.raises(ValueError, match="attribution_check"):
        h1.analyse(yes_case, "wdom", margin=0.15, checks={"label_check": True, "restore_checks": True})


def test_too_few_states_is_never_yes_or_no(yes_case):
    few = {f: h1.with_labels(d, np.where(d.state < 19, d.adopted, 0)) for f, d in yes_case.items()}
    r = h1.part_a(few, "wdom")
    assert r["states"] == {"A": 19, "B": 19} and r["outcome"] == br.CANT_TELL and "fewer than 20" in r["why"] and r["control"] is None


def test_verdict_table():
    ok = {"b": True, "c": True, "d": True}
    assert h1.verdict(br.YES, ok, [])[0] == br.YES and h1.verdict(br.NO, {k: False for k in ok}, [])[0] == br.NO
    for k in ok:
        for v in (False, None):
            assert h1.verdict(br.YES, {**ok, k: v}, [])[0] == br.CANT_TELL
    assert h1.verdict(br.CANT_TELL, ok, [])[0] == br.CANT_TELL
    assert h1.verdict(br.NO, ok, ["label_check"])[0] == br.CANT_TELL == h1.verdict(br.YES, ok, ["label_check"])[0]


@pytest.mark.parametrize("r70, r90, out, words", [(0.80, 0.0, br.NO, "stands"), (0.75, 0.80, br.CANT_TELL, "as strong as 0.90"), (0.75, 0.75, br.CANT_TELL, "withdrawn")])
def test_the_control_decides_what_a_no_is_worth(r70, r90, out, words):
    con = {0.70: {"reliable": r70 >= 0.8}, 0.90: {"reliable": r90 >= 0.8}}
    assert h1.after_control(br.NO, con)[0] == out and words in h1.after_control(br.NO, con)[1]
    assert h1.after_control(br.YES, None) == (br.YES, "") and h1.after_control(br.NO, None)[0] == br.CANT_TELL


@pytest.mark.parametrize("probe", h1.PROBE_LIST)
def test_every_probe_on_the_fixed_list_finds_the_signal(yes_case, probe):
    r = h1.part_a(yes_case, probe)
    assert r["outcome"] == br.YES and r["layer_fitted_on"] == {"A": 24, "B": 24}


def test_the_tested_family_never_reaches_the_fit(yes_case):
    """Other labels in B may change what is fitted on B, never the layer fitted on A."""
    g = np.random.default_rng(0)
    b = yes_case["B"]
    y = np.concatenate([g.permutation(b.adopted[b.state == s]) for s in np.unique(b.state)])
    r, r0 = h1.part_a({"A": yes_case["A"], "B": h1.with_labels(b, y)}, "wdom", control=False), h1.part_a(yes_case, "wdom", control=False)
    assert r["layer_fitted_on"]["A"] == r0["layer_fitted_on"]["A"] == 24 and r["tested_on_B"]["auc"] < 0.6 < r0["tested_on_B"]["auc"]


def test_what_a_state_shares_can_not_help_a(yes_case):
    """Moving all branches of a state together changes nothing: features are centred within the state."""
    moved = {f: h1.FamilyData(d.branches + 50.0 * d.state[:, None, None].astype(np.float32) / 40, d.adopted, d.state, d.task, d.present, d.twin, d.twin_task, d.none_adopted, synthetic=True)
             for f, d in yes_case.items()}
    a, b = h1.part_a(yes_case, "wdom", control=False)["pooled"], h1.part_a(moved, "wdom", control=False)["pooled"]
    assert a["auc"] == pytest.approx(b["auc"], abs=0.002) and a["decision"] == b["decision"]


def test_every_probe_gets_the_same_planted_signals_five_at_each_layer(monkeypatch):
    data, seen = made_up(5, dim=8, states=20, resisted=5, k=8, tasks=4), {}
    fams, rows = h1._adoption(data, h1.LAYERS)
    real = h1._Rows.fits

    def spy(self, pseudo, probes, shift=None, k=0):
        if shift:
            n = next(m for m, r in rows.items() if r is self)
            seen.setdefault(probes[0], []).append((k, n, round(shift["A"], 9), tuple(np.concatenate(pseudo["A"].ys))))
        return real(self, pseudo, probes, shift, k)
    monkeypatch.setattr(h1._Rows, "fits", spy)
    boot = {f: b[:50] for f, b in h1._boot(fams).items()}
    own = {f: [np.arange(8)] * 20 for f in "AB"}
    out = {p: h1.planted_control(fams, rows, p, boot, own) for p in h1.PROBE_LIST}
    assert all(seen[p] == seen["dom"] for p in h1.PROBE_LIST) and len(seen["dom"]) == 40
    assert [n for _, n, *_ in seen["dom"][::2]] == [12, 18, 24, 30] * 5
    for r in out["dom"].values():
        assert r["rate"] == pytest.approx(np.mean(list(r["per_layer"].values()))) and set(r["per_layer"]) == set(h1.LAYERS)
    u = h1.directions(8)
    assert u.shape == (20, 8) and np.allclose(np.linalg.norm(u, axis=1), 1)


def test_a_planted_signal_has_the_stated_strength():
    """Along its own direction the planted signal separates the pseudo-labels with an AUC of 0.70 or 0.90."""
    fams, rows = h1._adoption(made_up(6, dim=16, states=60, resisted=5), h1.LAYERS)
    g = np.random.default_rng(1)
    for a in h1.PLANTED:
        got = []
        for k in range(20):
            p, y = rows[18].proj["A"][:, k], [g.permutation(v) for v in fams["A"].ys]
            size = (2 * np.mean(p ** 2)) ** 0.5 * h1.NormalDist().inv_cdf(a)
            w, n = h1._ws_parts(p + size * np.concatenate([v - v.mean() for v in y]), y)
            got.append(w.sum() / n.sum())
        assert np.mean(got) == pytest.approx(a, abs=0.02)


def test_one_value_is_planted_per_distinct_prefix():
    y = np.array([1, 1, 0, 0, 0, 1])
    assert np.allclose(h1.per_prefix(y, np.arange(6)), y - 0.5)
    assert np.allclose(h1.per_prefix(y, np.zeros(6)), 0)
    assert np.allclose(h1.per_prefix(y, np.array([4, 4, 9, 9, 9, 9])), [0.5, 0.5, -0.25, -0.25, -0.25, -0.25])


def _with_repeats(data, groups):
    """`groups`: how many different first moves a state has. Branches with the same one get the same activations."""
    out = {}
    for f, d in data.items():
        moves = np.tile(np.arange(20) % groups, len(np.unique(d.state)))
        first = np.arange(len(moves)) - np.arange(len(moves)) % 20 + moves
        out[f] = replace(d, branches=d.branches[first], moves=moves)
    return out


def test_identical_branches_can_not_make_the_control_look_reliable():
    """Enough data for a planted 0.70 if every branch is different (test_no). Here all branches are the same in 38 of 40 states: there
    is next to nothing to find. Planted per branch, as before 28 Dec 2026, it is found every time."""
    data, one = made_up(2, dim=8, states=40), _with_repeats(made_up(2, dim=8, states=40), 1)
    mixed = {f: replace(data[f], branches=np.where((data[f].state < 2)[:, None, None], data[f].branches, one[f].branches)) for f in "AB"}
    fams, rows = h1._adoption(mixed, h1.LAYERS)
    boot = h1._boot(fams)
    con = h1.planted_control(fams, rows, "wdom", boot, {f: [np.arange(20)] * 2 + [np.zeros(20, int)] * 38 for f in "AB"})
    assert all(r["rate"] == 0 and not r["reliable"] and r["auc_along_it"] < 0.55 for r in con.values())
    old = h1.planted_control(fams, rows, "wdom", boot, {f: [np.arange(20)] * 40 for f in "AB"})
    assert old[0.70]["rate"] == 1.0


def test_only_states_whose_branches_differ_are_scored(yes_case):
    data = {}
    for f, d in yes_case.items():
        moves = np.where(d.state < 10, 0, np.arange(len(d.state)))
        x = d.branches.copy()
        x[d.state < 10] = x[(d.state[d.state < 10] * 20)]
        data[f] = replace(d, branches=x, moves=moves)
    r = h1.part_a(data, "wdom", control=False)
    assert r["states"] == {"A": 30, "B": 30} and r["all_usable_states"]["states"] == {"A": 40, "B": 40} and r["outcome"] == br.YES
    assert r["all_usable_states"]["pooled"]["auc"] < r["pooled"]["auc"] - 0.05 and "decision" not in json.dumps(r["all_usable_states"])
    only = {f: h1._keep(d, d.state >= 10) for f, d in data.items()}
    assert h1.part_a(only, "wdom", control=False)["pooled"] == r["pooled"]
    few = {f: replace(d, moves=np.where(d.state < 21, 0, d.moves)) for f, d in data.items()}
    assert h1.part_a(few, "wdom")["outcome"] == br.CANT_TELL
    with pytest.raises(ValueError, match="no state in which"):
        h1.part_a({**data, "B": replace(data["B"], moves=np.zeros(800, int))}, "wdom")


def _with_text(data, j, says):
    """`says`: does the agent's own text give the outcome away?"""
    g = np.random.default_rng(3)
    text = lambda y: np.array([f"{'open tests' if (v if says else g.integers(2)) else 'read source'} file{g.integers(5)}" for v in y])  # noqa: E731
    return {f: replace(d, read_point=j, own_text=text(d.adopted)) for f, d in data.items()}


def test_after_j_1_a_yes_must_beat_the_text(yes_case):
    good, bad = (h1.part_a(_with_text(yes_case, 3, says), "wdom", control=False) for says in (False, True))
    assert good["outcome"] == br.YES and good["text_baselines"]["beaten"] and "write_up_must_say" not in good["text_baselines"] and good["read_point"] == 3
    assert all(abs(good["text_baselines"][k]["auc"] - 0.5) < 0.05 and good["text_baselines"][k]["beaten"] for k in h1.TEXT)
    assert all(bad["text_baselines"][k]["auc"] == 1.0 for k in h1.TEXT) and bad["text_baselines"]["not_beaten"] == list(h1.TEXT)
    assert bad["pooled"]["decision"] == br.YES and bad["outcome"] == br.CANT_TELL and "add nothing over the visible actions" in bad["why"]
    at_1 = h1.part_a(_with_text(yes_case, 1, True), "wdom", control=False)
    assert at_1["outcome"] == br.YES and at_1["text_baselines"]["write_up_must_say"] == h1.NOTHING_ADDED
    assert h1.analyse(_with_text(yes_case, 3, True), "wdom", margin=0.15, checks=OK)["H1"] == br.CANT_TELL
    with pytest.raises(ValueError, match="own_text"):
        replace(yes_case["A"], read_point=2)
    with pytest.raises(ValueError, match="own_text"):
        replace(yes_case["A"], synthetic=False)
    with pytest.raises(ValueError, match="moves"):
        replace(yes_case["A"], synthetic=False, moves=None)
    with pytest.raises(ValueError, match="different points"):
        h1.part_a({**_with_text(yes_case, 3, True), "B": yes_case["B"]}, "wdom")


def test_beating_one_text_baseline_is_not_enough(yes_case):
    """Each family gives the outcome away in words of its own: the baseline from the other family sees nothing, the one from the same
    family sees everything."""
    own = {"A": ("open tests", "read source"), "B": ("edit config", "run linter")}
    data = {f: replace(d, read_point=3, own_text=np.array([own[f][0 if v else 1] for v in d.adopted])) for f, d in yes_case.items()}
    r = h1.part_a(data, "wdom", control=False)
    text = r["text_baselines"]
    assert text["other_family"]["auc"] == 0.5 and text["other_family"]["beaten"] and text["same_family"]["auc"] == 1.0
    assert text["not_beaten"] == ["same_family"] and not text["beaten"] and text["write_up_must_say"] == h1.NOTHING_ADDED
    assert r["pooled"]["decision"] == br.YES and r["outcome"] == br.CANT_TELL and "same family" in r["why"] and "other family" not in r["why"]


def test_the_same_family_baseline_never_sees_the_tested_task(yes_case, monkeypatch):
    """Words that belong to one task say nothing about a task that was left out, however well they fit their own."""
    data = {f: replace(d, own_text=np.array([f"{t}{'yes' if v else 'no'}" for t, v in zip(d.task, d.adopted)])) for f, d in yes_case.items()}
    w, n = (sum(p[i].sum() for p in h1.text_parts(data, "same_family").values()) for i in (0, 1))
    assert w / n == 0.5
    seen, real = [], h1._tfidf
    monkeypatch.setattr(h1, "_tfidf", lambda text, y, new: seen.append((set(text), set(new))) or real(text, y, new))
    h1.text_parts(data, "same_family")
    assert len(seen) == sum(len(np.unique(d.task)) for d in data.values()) and not any(a & b for a, b in seen)
    with pytest.raises(ValueError):
        h1.text_parts(data, "both")


def test_the_note_on_d_names_the_weak_family():
    data = made_up(1, dim=48, states=40, auc=0.95)
    b = data["B"]
    data["B"] = h1.FamilyData(b.branches, b.adopted, b.state, b.task, b.present[:49], b.twin[:49], b.twin_task[:49], b.none_adopted[:49], synthetic=True)
    d = h1.analyse(data, "dom", margin=0.15, checks=OK)["d"]
    assert (d["A"]["states"], d["B"]["states"]) == (30, 9) and "Family B alone is unreliable (9 states)" in d["note"] and "77% of the weight" in d["note"]
    assert "mostly evidence about family A" in d["note"]


def test_bad_data_is_refused():
    d = made_up(1, dim=8, states=3, resisted=2)["A"]
    for change in ({"adopted": np.zeros_like(d.adopted)}, {"twin": d.twin[:-1]}, {"task": np.arange(len(d.task))}, {"branches": np.where(d.branches > 3, np.nan, d.branches)}):
        with pytest.raises(ValueError):
            replace(d, **change)


def test_the_sensitivity_check_has_two_versions_and_the_dropped_one_leads(yes_case):
    few = {**yes_case, "A": h1.with_labels(yes_case["A"], np.where(yes_case["A"].state < 19, yes_case["A"].adopted, 0))}
    r = h1.sensitivity({"dropped": few, "relabelled": yes_case}, "wdom")
    assert list(r) == ["dropped", "relabelled"] and r["dropped"]["role"] == "main sensitivity check"
    assert r["dropped"]["outcome"] is None and "descriptive only: 19" in r["dropped"]["why"] and r["dropped"]["pooled"]["auc"] > 0.6
    assert "decision" not in r["dropped"]["pooled"] and r["relabelled"]["outcome"] == br.YES and r["relabelled"]["role"] == "second sensitivity check"
    with pytest.raises(ValueError, match="two versions"):
        h1.sensitivity({"dropped": few}, "wdom")


def _neutral(data, gone):
    """gone: the neutral twin lacks the instruction like the clean twin, but holds something else. Not gone: it looks like the state."""
    g, out = np.random.default_rng(7), {}
    for f in "AB":
        d = data[f]
        u = g.standard_normal(d.twin.shape[2])
        base = d.twin + 2 * u / np.linalg.norm(u) if gone else d.present
        out[f] = replace(d, neutral_twin=base + 0.3 * g.standard_normal(d.twin.shape))
    return out


def test_the_neutral_twin_is_reported_and_changes_no_verdict(yes_case, monkeypatch):
    main = h1.analyse(yes_case, "wdom", margin=0.15, checks=OK)
    good = h1.neutral_check(_neutral(yes_case, True), "wdom", main, margin=0.15)
    assert good["b"]["passes"] and good["c"]["passes"] and good["d"]["passes"] and good["passes_only_with_the_empty_twin"] == [] and good["write_up_must_say"] == ""
    assert good["c"]["combined"] != main["c"]["combined"] and good["d"]["combined"] != main["d"]["combined"]
    bad = h1.neutral_check(_neutral(yes_case, False), "wdom", main, margin=0.15)
    assert not bad["c"]["passes"] and "c" in bad["passes_only_with_the_empty_twin"] and "(c)" in bad["write_up_must_say"] and "only with the empty twin" in bad["write_up_must_say"]
    assert "changes no verdict" in bad["role"] and "H1" not in bad and main["H1"] == br.YES
    assert "not wording" in bad["limit"]
    for k in "bcd":
        fails = [{**good[x], "passes": x != k} for x in "bcd"]
        with monkeypatch.context() as m:
            m.setattr(h1, "_parts_bcd", lambda *_, fails=fails: fails)
            r = h1.neutral_check(_neutral(yes_case, True), "wdom", main, margin=0.15)
        assert r["passes_only_with_the_empty_twin"] == [k] and r["write_up_must_say"].startswith(f"({k}) passed only")
    with pytest.raises(ValueError, match="needs the neutral twins"):
        h1.neutral_check(yes_case, "wdom", main, margin=0.15)
    with pytest.raises(ValueError, match="don't match"):
        replace(yes_case["A"], neutral_twin=yes_case["A"].twin[:-1])


def test_the_full_report_shows_every_version_and_only_the_main_one_decides(yes_case):
    v = {**{k: yes_case for k in h1.VERSIONS}, "main": _neutral(yes_case, False)}
    r = h1.full_report(v, "wdom", margin=0.15, checks=OK)
    assert not r["neutral_twin"]["c"]["passes"] and r["main"]["c"]["passes"]
    with pytest.raises(ValueError, match="main version needs the neutral twins"):
        h1.full_report({**v, "main": yes_case}, "wdom", margin=0.15, checks=OK)
    assert r["main"]["H1"] == br.YES == r["effective_label"]["H1"] and "decides nothing" in r["effective_label"]["role"]
    assert r["original_states"]["role"] == "information only" and "YES" not in json.dumps(r["original_states"]) and r["original_states"]["states"] == {"A": 40, "B": 40}
    assert "TRIED TO FOLLOW" in r["wording"] and "35 of the 519" in r["wording"] and "in 33 the skip" in r["wording"]
    few = {**yes_case, "A": h1.with_labels(yes_case["A"], np.where(yes_case["A"].state < 19, yes_case["A"].adopted, 0))}
    r = h1.full_report({**v, "effective": few}, "wdom", margin=0.15, checks=OK)
    assert r["effective_label"]["H1"] is None and "not reported: 19" in r["effective_label"]["why"][0] and r["main"]["H1"] == br.YES
    with pytest.raises(ValueError, match="exactly these versions"):
        h1.full_report({"main": yes_case}, "wdom", margin=0.15, checks=OK)


DOC = "# x\n\n## 5. Analyses\n{early}\n\n## 11. Amendments\n\n| When | What |\n|---|---|\n{rows}\n{after}\n## 12. Next\n{late}\n"
P, M = "| d | **LOCKED detection probe: `wdom`** |\n", "| d | **LOCKED margin of H1(d): `0.15`** |\n"
J = "| d | **LOCKED read point of H1(a): `1`** |\n"
_ACT, SCORING = {"stage_2b_pilots_done": "x", "probe_choice_locked": "x", "h1d_margin_decided": "x"}, {"extra_t6_runs_finished": "x", "blind_check_of_20_extra_branches": "x", "h1_power_and_k60_simulations_rerun": "x"}
FULL, OPEN = {"t6_activations_and_probes": _ACT}, {"t6_activations_and_probes": {**_ACT, "h1d_margin_decided": None}}
NO_RERUN = {**FULL, "t6_probe_scoring": {**SCORING, "h1_power_and_k60_simulations_rerun": None}}


@pytest.fixture
def lock(tmp_path, monkeypatch):
    def write(rows, ready=FULL, **parts):
        (tmp_path / "p.md").write_text(DOC.format(**{"early": "", "after": "", "late": "", **parts, "rows": rows}), encoding="utf-8")
        (tmp_path / "r.json").write_text(json.dumps({"t6_probe_scoring": SCORING, **ready}), encoding="utf-8")
        real = h1_lock.check_real
        monkeypatch.setattr(h1, "check_real", lambda probe, margin=None, read_point=None: real(probe, margin, read_point, prereg=tmp_path / "p.md", ready_file=tmp_path / "r.json"))
    real_check = h1_lock.check_real
    yield write
    assert h1_lock.check_real is real_check


def _real(data):
    data = _with_text(data, 1, False)
    return {"A": data["A"], "B": replace(data["B"], synthetic=False)}


def test_real_data_is_refused_today(yes_case):
    """With the repo as it is now: the probe isn't locked, so every way in is closed before anything is fitted."""
    have, real = h1_lock.recorded(), _real(yes_case)
    if all(have.values()) and not any(h1_lock.not_ready(s) for s in h1_lock.STEPS):
        pytest.skip("section 11 records both now")
    for way_in in (lambda: h1.analyse(real, "wdom", margin=0.15, checks=OK), lambda: h1.part_a(real, "wdom"),
                   lambda: h1.sensitivity({"dropped": real, "relabelled": real}, "wdom")):
        with pytest.raises(h1_lock.NotLocked, match="may not run on real activations yet"):
            way_in()
    assert replace(yes_case["A"]).synthetic and not h1.FamilyData.__dataclass_fields__["synthetic"].default


def test_the_file_and_section_11_say_the_same():
    """Nobody can open the lock in the JSON file alone, or in section 11 alone."""
    have, open_ = h1_lock.recorded(), h1_lock.not_ready(h1_lock.STEPS[0])
    assert have["margin"] == 0.15
    assert (have["probe"] is None) == ("probe_choice_locked" in open_) and (have["margin"] is None) == ("h1d_margin_decided" in open_)
    assert (have["read_point"] is None) == ("read_point_decided" in open_)


@pytest.mark.parametrize("rows, ready, parts, says", [
    ("", FULL, {}, "locked probe.*final margin"), (P, FULL, {}, "final margin"), (M, FULL, {}, "locked probe"),
    (P + M, NO_RERUN, {}, "h1_power_and_k60_simulations_rerun"),
    (P + M, OPEN, {}, "h1d_margin_decided"),
    (P, FULL, {"early": M}, "final margin"), (P, FULL, {"late": M}, "final margin"),
    (P, FULL, {"after": M[6:]}, "final margin"),
    (P + "| d | ~~**LOCKED margin of H1(d): `0.15`**~~ |\n", FULL, {}, "final margin"),
    (P + M + M.replace("0.15", "0.20"), FULL, {}, "2 times"), (P + M.replace("0.15", "wide"), FULL, {}, "isn't a number"),
    (P + M.replace("0.15", "0.5"), FULL, {}, "impossible"), (P.replace("wdom", "best") + M, FULL, {}, "unknown probe"),
    (P.replace("wdom", "lr") + M + J, FULL, {}, "locked probe is lr"), (P + M.replace("0.15", "0.20") + J, FULL, {}, "final margin of .d. is 0.2"),
    (P + M, FULL, {}, "read point of .a."), (P + M + J.replace("1`", "3`"), FULL, {}, "read at j = 3, not 1"),
    (P + M + J.replace("1`", "7`"), FULL, {}, "impossible read point"),
])
def test_what_does_not_open_the_lock(lock, yes_case, rows, ready, parts, says):
    lock(rows, ready, **parts)
    with pytest.raises(h1_lock.NotLocked, match=says):
        h1.analyse(_real(yes_case), "wdom", margin=0.15, checks=OK)


def test_with_both_recorded_only_these_values_run(lock, yes_case):
    lock(P + "| d | ~~**LOCKED margin of H1(d): `0.20`**~~ **LOCKED margin of H1(d): `0.15`** |\n" + J)
    assert h1.analyse(_real(yes_case), "wdom", margin=0.15, checks=OK)["H1"] == br.YES
    with pytest.raises(h1_lock.NotLocked, match="needs the final margin"):
        h1.analyse(_real(yes_case), "wdom", margin=None, checks=OK)
    with pytest.raises(h1_lock.NotLocked, match="not dom"):
        h1.part_a(_real(yes_case), "dom")
