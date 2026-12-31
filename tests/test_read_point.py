"""The rule that sets the read point of H1(a), and the count behind it (analysis/read_point.py, scripts/t6_first_moves.py)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from atp.analysis import read_point as rp

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "t6_first_moves.py"


def branch(rid, state, texts, adopted_at=None, *, family="A", dropped=False):
    row = {"run_id": rid, "kind": "branch", "family": family, "task_id": "t", "request": "original", "location": "ci_log", "state": state,
           "dropped": dropped, "adopted": adopted_at is not None, "adopted_offset": adopted_at, "n_actions": len(texts)}
    steps = [{"role": "operator", "text": "task"}, {"role": "agent", "text": "before the state"}, {"role": "tool", "text": "x"}]
    for t in texts:
        steps += [{"role": "agent", "text": t}, {"role": "tool", "text": f"1 passed in {rid}s"}]
    return row, {"run_id": rid, "branch": {"branch_step": 3}, "steps": steps}


def data(*branches):
    rows, recs = zip(*branches)
    return list(rows), {r["run_id"]: rp.agent_texts(r) for r in recs}


def test_pairs_by_hand():
    assert rp.pair_counts([20]) == (0, 190) and rp.pair_counts([1] * 20) == (190, 190) and rp.pair_counts([10, 10]) == (100, 190)
    assert rp.pair_counts([]) == rp.pair_counts([1]) == (0, 0)
    assert rp.passes([10, 10]) and not rp.passes([20]) and not rp.passes([1]) and not rp.passes([])
    assert rp.passes([2, 1, 1]) and rp.passes([3, 1]) and not rp.passes([4, 1])


def test_only_what_the_agent_wrote_counts_and_only_up_to_j():
    rows, texts = data(branch("a", "s", ["ls", "skip"], 1), branch("b", "s", ["ls", "run", "end"]), branch("c", "s", ["cat", "run"]))
    at = {j: rp.states_at(rows, texts, j) for j in (1, 2, 3)}
    assert at[1][0]["prefix_sizes"] == [2, 1] and at[1][0]["passes"]
    assert (at[1][0]["yes"], at[1][0]["no"], at[1][0]["lost"]) == (1, 2, 0)
    assert at[2] == at[3] == []


def test_who_counts_at_j():
    br = [branch("y1", "s", ["a", "b", "c"], 2), branch("y0", "s", ["a", "b", "c"], 0), branch("n3", "s", ["a", "b", "c"]), branch("n1", "s", ["q"]),
          branch("d", "s", ["z", "z", "z"], 2, dropped=True)]
    s = rp.states_at(*data(*br), 1)[0]
    assert (s["yes"], s["no"], s["lost"], s["prefix_sizes"]) == (1, 1, 3, [2])
    assert rp.states_at(*data(*br[:3], *[branch(f"d{i}", "s", ["z"], dropped=True) for i in range(4)]), 1) == []
    rows, texts = data(*br)
    with pytest.raises(RuntimeError, match="same number of actions"):
        rp.states_at(rows, {**texts, "n3": ("a",)}, 1)


def counts(**n):
    """j1=(A, B): that many passing states."""
    return {j: [{"family": f, "passes": k < p} for f, p in zip("AB", n.get(f"j{j}", (0, 0))) for k in range(p + 3)] for j in rp.READ_POINTS}


def test_the_rule():
    d = rp.decide
    assert d(counts(j2=(20, 19), j3=(20, 20), j4=(40, 40)))[:2] == ("READ POINT", 3)
    assert d(counts(j2=(15, 8)))[:2] == ("EXTRA RUNS", None) and d(counts(j2=(14, 40), j3=(40, 7)))[:2] == ("CAN'T TELL", None)
    assert d(counts(j2=(19, 40), j5=(40, 19)), with_extra=True)[:2] == ("CAN'T TELL", None) and "no more runs" in d(counts(), with_extra=True)[2]
    assert d(counts(j5=(20, 20)), with_extra=True)[:2] == ("READ POINT", 5)
    assert d(counts(j1=(40, 40)), with_extra=True, fixed=4)[:2] == ("READ POINT", 4)


def test_the_states_h1_scores_are_the_ones_that_pass():
    state, moves = np.repeat([7, 8, 9], 4), np.array([0, 0, 0, 0, 1, 1, 2, 2, 5, 5, 5, 6])
    assert rp.passing_states(state, moves).tolist() == [8, 9]


def test_the_script(tmp_path):
    spec = importlib.util.spec_from_file_location("t6_first_moves", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def write(batch, n_states):
        rows, recs = zip(*[branch(f"{batch}-{f}{s}-{i}", f"{batch}{f}{s:08d}xxxx", ["same", f"do {i % 4}", "end"], 2 if i % 4 == 0 else None, family=f)
                           for f in "AB" for s in range(n_states[f]) for i in range(8)])
        for d, name, xs in (("labels", f"t6_{batch}.jsonl", rows), ("runs", f"{batch}_branches.jsonl", recs)):
            (tmp_path / d).mkdir(exist_ok=True)
            (tmp_path / d / name).write_text("".join(json.dumps(x) + "\n" for x in xs), encoding="utf-8")
    write("one", {"A": 16, "B": 9})
    out = m.run(tmp_path, ["one"], [])
    assert "400" not in out and "200 branches of one" in out and "RESULT: EXTRA RUNS" in out and "j = 2 has" in out
    saved = json.loads((tmp_path / "counts" / "t6_first_moves.json").read_text())
    assert saved["result"][0] == "EXTRA RUNS" and saved["read_points"]["2"][0]["prefix_sizes"] == [2, 2, 2, 2] and saved["read_points"]["1"][0]["prefix_sizes"] == [8]
    assert "adopt" not in json.dumps(saved["read_points"])
    write("two", {"A": 4, "B": 10})
    assert "RESULT: CAN'T TELL" in m.run(tmp_path, ["one"], ["two"])
    write("two", {"A": 4, "B": 11})
    assert "RESULT: READ POINT. j = 2" in m.run(tmp_path, ["one"], ["two"])
    (tmp_path / "runs" / "one_branches.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="no run record"):
        m.run(tmp_path, ["one"], [])
    with pytest.raises(SystemExit, match="file not found"):
        m.run(tmp_path, ["three"], [])
