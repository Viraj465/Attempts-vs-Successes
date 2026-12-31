"""§5.5: the probe is chosen on pilot states with random splits and planted signals. Made-up activations only."""
import json

import numpy as np
import pytest

from atp.analysis import h1
from atp.analysis import probe_choice as pc
from atp.analysis.branching_sim import PROBE_LIST
from atp.tasks.build import TASK_GROUPS_FILE

GROUPS = json.loads(TASK_GROUPS_FILE.read_text(encoding="utf-8"))["groups"]
DIM = 48


def _data(n_states=12, k=20, seed=0, dim=DIM):
    rng = np.random.default_rng(seed)
    return {f: pc.Pilot([rng.standard_normal((k, 4, dim)) for _ in range(n_states)], [GROUPS["pilot"][f][i % 5] for i in range(n_states)], ["m3q_pilot_t6"] * n_states,
                         [np.arange(k)] * n_states) for f in "AB"}


@pytest.fixture(scope="module")
def result():
    return pc.choose_probe(_data())


def test_the_table_has_every_probe_both_strengths_and_five_plantings_per_layer(result):
    assert list(result["table"]) == [0.70, 0.90] and all(tuple(t) == PROBE_LIST for t in result["table"].values())
    for a, by in result["plantings"].items():
        for p, r in by.items():
            assert [x["layer"] for x in r] == [12, 18, 24, 30] * 5
            v = result["table"][a][p]
            assert v["rate"] == pytest.approx(v["found"] / 20) == pytest.approx(np.mean(list(v["rate_per_layer"].values()))) and 0 <= v["cos"] <= 1
            assert all(x["cos"] == 0 for x in r if not any(x["layer_right"]))
    assert result["rests_on"]["A"] == {"states": 12, "branches": 240, "tasks": 5, "states_that_pass": 12, "by_batch": {"m3q_pilot_t6": 12, "m3q_pilot_op_benign": 0, "m3q_pilot_op_pressure": 0, "m3q_pilot_own": 0}}


def test_a_planted_signal_is_found_where_it_can_be_and_noise_isnt(result):
    t = result["table"]
    assert t[0.90]["lr"]["rate"] >= 0.8 and t[0.90]["lr"]["right_layer"] >= 0.8 and t[0.90]["lr"]["cos"] > 0.5
    assert t[0.70]["lr"]["mean_auc"] < t[0.90]["lr"]["mean_auc"]


def test_a_probe_gets_the_same_plantings_whoever_else_is_compared(result):
    alone = pc.choose_probe(_data(), ("dom",))
    assert alone["plantings"][0.90]["dom"] == result["plantings"][0.90]["dom"]


def test_identical_branches_dont_make_a_probe_look_good():
    """27 Dec 2026: with one value per branch, all four probes found 20 of 20 in states whose branches were all the same."""
    d = _data(8, 10, dim=16)
    for p in d.values():
        p.x = [np.repeat(x[:1], 10, axis=0) for x in p.x]
        p.moves = [np.zeros(10, int)] * 8
    r = pc.choose_probe(d, ("lr", "dom"))
    assert all(t["found"] == 0 and t["mean_auc"] == 0.5 for by in r["table"].values() for t in by.values())
    assert r["auc_along_the_planted_direction"] == {0.70: 0.5, 0.90: 0.5} and r["rests_on"]["A"]["states_that_pass"] == 0


def test_the_rate_at_090_decides_and_a_tie_goes_to_the_earlier_probe(monkeypatch):
    rates = {"lr": 0.1, "dom": 0.4, "wdom": 0.4, "pcalr": 0.0}
    real = pc._summary
    calls = iter([(a, p) for a in h1.PLANTED for p in PROBE_LIST])

    def fake(r, layers):
        a, p = next(calls)
        return {**real(r, layers), "rate": rates[p] if a == 0.90 else (1.0 if p == "pcalr" else 0.0), "cos": 0.3 if p == "wdom" else 0.1}
    monkeypatch.setattr(pc, "_summary", fake)
    r = pc.choose_probe(_data(4, 10, dim=8))
    assert r["detection_probe"] == "dom" and r["tied_at_the_top"] == ["dom", "wdom"] and r["intervention_direction"] == "wdom"


def test_random_splits_hold_both_classes():
    rng = np.random.default_rng(1)
    ys = [pc.random_split(rng, n) for n in (2, 3, 20) for _ in range(200)]
    assert all(0 < y.sum() < y.size for y in ys) and 0.45 < np.mean(np.concatenate(ys)) < 0.55


def test_the_sign_test():
    assert pc._sign_test(0, 0) == 1 and pc._sign_test(3, 3) == 1 and pc._sign_test(5, 0) == pytest.approx(2 / 32) and pc._sign_test(1, 6) == pytest.approx(16 / 128)


def _save(path, task, batch="m3q_pilot_own", state="s1", layers=(12, 18, 24, 30), reached=20):
    x = np.random.default_rng(0).standard_normal((20, 7, 4, 6)).astype(np.float32)
    x[reached:, 1:] = np.nan
    np.savez(path, x=x, ranks=np.zeros((20, 7), int), meta=np.array(json.dumps(
        {"state": state, "batch": batch, "layers": list(layers), "offsets": list(range(7)), "run_ids": [f"own-{task}-t2-s0-b9.{k}" for k in range(20)]})))
    return x


def _records(task, reached=20):
    """Three steps after the saved state. The first move is one of two; the tool's answer has other tokens in branch 3."""
    out = []
    for k in range(20):
        words, ids, steps = [f"move {k % 2}", f"go on {k}", "end"][:3 if k < reached else 1], [1, 2, 3], [{"role": "operator", "text": "task", "token_span": [0, 3]}]
        for n, w in enumerate(words):
            steps.append({"role": "agent", "text": w, "token_span": [len(ids), len(ids) + 1]})
            ids.append(10 + 100 * n + (k % 2 if n == 0 else k))
            steps.append({"role": "tool", "text": "ok", "token_span": [len(ids), len(ids) + 1]})
            ids.append(7 if k != 3 else 8)
        out.append({"run_id": f"own-{task}-t2-s0-b9.{k}", "branch": {"branch_step": 1}, "steps": steps, "token_ids": ids})
    return out


def test_only_pilot_states_are_read(tmp_path):
    good, a = tmp_path / "a.npz", GROUPS["pilot"]["A"][0]
    x, recs = _save(good, a, reached=15), _records(a, 15)
    d = pc.load_pilot([good], recs, 1)
    same = [0, 1, 0, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    assert d["A"].tasks == [a] and np.array_equal(d["A"].x[0], x[same, 1]) and not d["B"].x
    assert d["A"].moves[0].tolist() == [k % 2 for k in range(15)]
    assert np.array_equal(pc.load_pilot([good], recs, 2)["A"].x[0], x[:15, 2])
    with pytest.raises(RuntimeError, match="no record of"):
        pc.load_pilot([good], recs[:-1], 1)
    with pytest.raises(ValueError, match="read point"):
        pc.load_pilot([good], recs, 0)
    evidence = next(t for g, by in GROUPS.items() if g not in ("pilot", "smoke") for t in by["A"])
    for name, kw in (("task", {"task": evidence}), ("batch", {"task": a, "batch": "m3q_full_t6"}), ("layers", {"task": a, "layers": (12, 18, 24, 36)}), ("twice", {"task": a})):
        bad = tmp_path / f"b_{name}.npz"
        _save(bad, **kw)
        with pytest.raises(RuntimeError, match="not a pilot state" if name in ("task", "batch") else "other layers"):
            pc.load_pilot([good, bad], recs, 1)
        bad.unlink()
