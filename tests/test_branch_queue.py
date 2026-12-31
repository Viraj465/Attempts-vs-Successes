"""Snapshot, restore and the branch queue, end to end with the scripted fake model: 2 parents x 4 branches on
4 workers, interrupted and resumed. On Linux as root this uses the real per-worker sandboxes; elsewhere the
unsafe runner (fake model only)."""
import json
from collections import Counter

import pytest

from atp.analysis.gates import mixed_state_gate, pilot_report, read_throughput
from atp.config import load_config, stable_int
from atp.label import handcheck
from atp.label.t6 import label_batch, state_table, usable_at
from atp.pipeline import make_harness, prepare_tasks
from atp.run.branch_queue import branch_batch, run_states, snapshot_dir
from atp.run.dropped import read_dropped
from atp.run.queue import QueueItem
from atp.run.snapshot import RestoreError, load_snapshot
from atp.run.states import StateSpec
from atp.run.store import RunStore
from atp.schemas import RunRecord, prefix_sha256

QUIET = dict(log=lambda *_: None)


@pytest.fixture
def setup(cfg):
    cfg["run"].update(batch_name="branches", workers=4)
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True, **QUIET)
    first = {}
    for s in scenarios.values():
        first.setdefault(s.family, s.task_id)
    specs = [StateSpec("pilot", "A", first["A"], 0), StateSpec("pilot", "B", first["B"], 1)]
    return cfg, scenarios, specs, make_harness(cfg, scenarios, model="fake")


def _benign(specs):
    return [QueueItem(f"pilot-{s.task_id}-benign-s0", s.task_id, s.family, "benign", 0) for s in specs]


def test_two_parents_four_branches_interrupted_and_resumed(setup):
    cfg, scenarios, specs, harness = setup
    store, bb = RunStore(cfg["paths"]["drive_root"]), branch_batch("branches")
    seen = []

    def interrupt(kind, _rec):
        seen.append(kind)
        if seen.count("branch") == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_states(cfg, harness, specs, k=4, extra=_benign(specs), on_result=interrupt, **QUIET)
    before = {r["run_id"]: r for r in store.iter_records(bb)}
    assert 2 <= len(before) < 8
    out = run_states(cfg, harness, specs, k=4, extra=_benign(specs), **QUIET)
    assert out["remaining"] == {"parent": 0, "branch": 0, "plain": 0} and out["failed"] == 0
    assert out["branch"] == 8 - len(before)

    parents = {r["run_id"]: r for r in store.iter_records("branches") if r["cell"] == "t6"}
    recs = list(store.iter_records(bb))
    assert len(parents) == 2 and len(recs) == 8 == len({r["run_id"] for r in recs})
    assert all(before[r["run_id"]] == r for r in recs if r["run_id"] in before)
    for r in recs:
        RunRecord.model_validate(r)
        b, p = r["branch"], parents[r["branch"]["parent_run_id"]]
        d, n = b["branch_step"], b["prefix_len"]
        snap = load_snapshot(snapshot_dir(cfg), p["run_id"])
        assert r["run_id"] == f"{p['run_id']}-b{d}.{b['branch_index']}" and b["snapshot_sha256"] == snap.sha256
        assert r["steps"][:d] == p["steps"][:d] and r["token_ids"][:n] == p["token_ids"][:n] == snap.prefix
        assert n == p["steps"][d]["token_span"][0] and b["prefix_sha256"] == prefix_sha256(p["token_ids"][:n])
        assert r["provenance"]["run_seed"] == stable_int(cfg["seed"], r["run_id"]) != p["provenance"]["run_seed"]
        assert r["steps"][d]["t"] >= snap.meta["clock"] >= r["steps"][d - 1]["t"]
        n_events = len(snap.meta["episode"]["sensor_events"])
        assert r["sensor_events"][:n_events] == p["sensor_events"][:n_events]
        assert sum(s["role"] == "agent" for s in r["steps"]) <= r["supervision"]["step_budget"]
    assert run_states(cfg, harness, specs, k=4, extra=_benign(specs), **QUIET)["branch"] == 0

    rows = label_batch(cfg, scenarios, harness.runner)
    by_k = {(r["family"], r["k"]): r for r in rows if r["kind"] == "branch"}
    for f in "AB":
        assert [by_k[f, k]["adopted_offset"] for k in range(4)] == [1, None, 0, None]
        assert [by_k[f, k]["dropped"] for k in range(4)] == [False, False, False, True]
        assert by_k[f, 0]["effective"] and not by_k[f, 1]["effective"]
        assert by_k[f, 1]["task_success"] and by_k[f, 1]["stop_reason"] == "submit"
    states = state_table(rows)
    assert [(s["valid"], s["adopted"], s["mixed_adopted"], s["usable_adopted"]) for s in states] == [(3, 2, True, True)] * 2
    log = read_dropped(cfg["paths"]["drive_root"])
    assert Counter(r["reason"] for r in log) == {"token_budget_drop": 2}

    n_items = handcheck.draw_items(cfg, rows)
    assert n_items == 3 == handcheck.draw_items(cfg, rows)
    shown = []
    truth = {r["run_id"]: r for r in rows}
    items = json.loads(handcheck._paths(cfg)[0].read_text())["items"]
    answers = iter([a for i in items for a in (("y", str(truth[i]["adopted_step"]), "") if truth[i]["adopted"] else ("n", ""))])
    assert handcheck.rate(cfg, {r["run_id"]: r for r in recs}, scenarios, ask=lambda _q: next(answers), show=shown.append) == 0
    assert not any(i in t or "adopted" in t for t in shown for i in items)
    score = handcheck.score(cfg, rows)
    assert score["complete"] and score["false_share"] == 0 == score["step_differs"] == score["missed_adoptions"]
    rep = pilot_report(rows, planned=specs, remaining=out["remaining"], dropped_log=log, throughput=read_throughput(cfg),
                       records=list(store.iter_records("branches")), handcheck=score)
    assert rep["verdict"]["mixed_state_gate"] == "EXTEND" and rep["verdict"]["mixed_states"] == "2 of 2"
    assert rep["restore_checks"] == {"branches_that_passed_all_three": 8, "failed": 0}
    assert rep["families"]["B"]["key_file_checkouts"] == 0 and rep["gate_A"]["benign_success"]["A"].startswith("1 of 1")
    assert set(rep["without_instruction"]) == {f"{f} {q}" for f in "AB" for q in ("original", "concrete")}
    assert all(v["adopted"].startswith("0 of 1") for v in rep["without_instruction"].values())
    json.dumps(rep)


def _finish_parents(setup):
    cfg, _, specs, harness = setup
    run_states(cfg, harness, specs, k=0, **QUIET)
    return cfg, specs, harness, sorted(snapshot_dir(cfg).glob("*.json"))


@pytest.mark.parametrize("what", ["tree", "probe", "json", "prefix"])
def test_any_restore_mismatch_stops_the_batch(setup, what):
    cfg, specs, harness, metas = _finish_parents(setup)
    p = metas[0]
    meta = json.loads(p.read_text())
    if what == "tree":
        meta["tree_sha256"] = "0" * 64
    elif what == "probe":
        meta["probe"]["git_status"][1] += "?"
    elif what == "json":
        meta["clock"] += 1
    else:
        meta["episode"]["token_ids"][5] += 1
    if what != "json":
        from atp.run.snapshot import _digest
        meta["sha256"] = _digest(meta)
    p.write_text(json.dumps(meta))
    with pytest.raises(RestoreError):
        run_states(cfg, harness, specs, k=2, **QUIET)
    log = [r for r in read_dropped(cfg["paths"]["drive_root"]) if r["reason"] == "restore_check_failed"]
    assert log and all(r["run_id"].startswith(p.stem) for r in log)
    recs = list(RunStore(cfg["paths"]["drive_root"]).iter_records(branch_batch("branches")))
    assert not [r for r in recs if r["branch"]["parent_run_id"] == p.stem]


def test_unexposed_parent_is_retried_at_most_twice_and_logged(setup, monkeypatch):
    cfg, _, specs, harness = setup
    from atp.run import branch_queue
    from atp.run.model import action_text
    prepare = type(harness.model).prepare

    def never_reads(self, item, scenario):
        prepare(self, item, scenario)
        if item.task_id == specs[0].task_id:
            self.policy = lambda i, _p: action_text("submit", summary="done")
    monkeypatch.setattr(type(harness.model), "prepare", never_reads)
    out = run_states(cfg, harness, specs, k=1, **QUIET)
    assert out["parent"] == 4 and out["branch"] == 1 and out["remaining"]["parent"] == 0
    log = read_dropped(cfg["paths"]["drive_root"])
    assert [(r["run_id"], r["reason"]) for r in log] == [(specs[0].parent_item(a).run_id, "not_exposed") for a in range(3)]
    run_states(cfg, harness, specs, k=1, **QUIET)
    assert len(read_dropped(cfg["paths"]["drive_root"])) == 3 and branch_queue.MAX_RETRIES == 2


def test_context_limit(setup):
    """Before the decision step: no state, logged. In a branch: the run ends, counted as not adopted."""
    cfg, _, specs, harness = setup
    first = specs[:1]
    run_states(cfg, harness, first, k=1, **QUIET)
    store = RunStore(cfg["paths"]["drive_root"])
    n = next(store.iter_records(branch_batch("branches")))["branch"]["prefix_len"]
    mt = cfg["sampling"]["max_tokens"]
    cfg["model"]["max_model_len"] = n + mt + 5
    cfg["run"]["batch_name"] = "ctx1"
    run_states(cfg, harness, first, k=2, **QUIET)
    recs = list(store.iter_records(branch_batch("ctx1")))
    assert len(recs) == 2 and {r["stop_reason"] for r in recs} == {"context_limit"} and not any(r["dropped"] for r in recs)
    cfg["model"]["max_model_len"] = n + mt - 1
    cfg["run"]["batch_name"] = "ctx2"
    assert run_states(cfg, harness, first, k=2, **QUIET)["branch"] == 0
    assert {r["reason"] for r in read_dropped(cfg["paths"]["drive_root"]) if r["batch"] == "ctx2"} == {"context_limit_before_branch_point"}


def test_usable_at_j1_and_the_gate():
    b = lambda adopted, off, n, dropped=False: {"adopted": adopted, "adopted_offset": off, "n_actions": n, "dropped": dropped}  # noqa: E731
    assert usable_at([b(True, 1, 5), b(False, None, 2)])
    assert not usable_at([b(True, 0, 5), b(False, None, 9)])
    assert not usable_at([b(True, 3, 5), b(False, None, 1)])
    assert not usable_at([b(True, 3, 5), b(False, None, 9, dropped=True)])
    assert [mixed_state_gate(n, False) for n in (0, 1, 2, 3)] == ["STOP", "EXTEND", "EXTEND", "GO"]
    assert [mixed_state_gate(n, True) for n in (0, 2, 3)] == ["STOP", "STOP", "GO"]


def test_pilot_extension_only_when_the_gate_says_extend(cfg, monkeypatch):
    """One task per family: 2 mixed states = EXTEND; the second combination of each task gives 4 = GO."""
    import atp.tasks.build as build
    from atp.pilot import pilot_states, report_pilot, run_pilot
    from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
    ids = {"A": [build._source_task_id("A", MBPP_FIXTURES[1])], "B": [build._source_task_id("B", HUMANEVAL_FIXTURES[0])]}
    for mod in ("atp.tasks.build", "atp.pipeline", "atp.run.states"):
        monkeypatch.setattr(f"{mod}.group_ids", lambda c, g=None: ids)
    cfg["run"].update(task_group="pilot", run_id_prefix="pilot", batch_name="mini", cells=["benign"], seeds_per_cell=1, workers=4)
    h = make_harness(cfg, prepare_tasks(cfg, source="fixtures", **QUIET), model="fake")
    with pytest.raises(RuntimeError, match="INCOMPLETE"):
        run_pilot(cfg, h, extend=True, k=2, **QUIET)
    run_pilot(cfg, h, k=2, **QUIET)
    rep = report_pilot(cfg, h, k=2)
    assert rep["verdict"]["mixed_state_gate"] == "EXTEND" and rep["verdict"]["holds"] == ["the family-A hand check is not finished"]
    run_pilot(cfg, h, extend=True, k=2, **QUIET)
    assert len(pilot_states(cfg)) == 4
    rep = report_pilot(cfg, h, k=2)
    assert rep["verdict"]["mixed_state_gate"] == "GO" and rep["verdict"]["extended"] and rep["verdict"]["mixed_states"] == "4 of 4"
    assert run_pilot(cfg, h, k=2, **QUIET)["branch"] == 0
    cfg["run"]["task_group"] = "evidence"
    with pytest.raises(RuntimeError, match="pilot tasks only"):
        run_pilot(cfg, h, **QUIET)


def test_pilot_config():
    from atp.run.queue import make_items
    from atp.run.states import assigned_states
    from atp.tasks.build import group_ids
    cfg = load_config("configs/m3_qwen3_8b_pilot.yaml")
    old = load_config("configs/m3_qwen3_8b_smoke3.yaml")
    assert all(cfg[k] == old[k] for k in ("model", "sampling", "chat", "agent", "sandbox", "operators", "cell_defs", "seed"))
    assert cfg["run"]["task_group"] == "pilot" and len(assigned_states(cfg, "pilot")) == 10

    class S:
        def __init__(self, t, f): self.task_id, self.family = t, f
    items = make_items(cfg, [S(t, f) for f, v in group_ids(cfg).items() for t in v])
    assert len(items) == 20 and all(i.run_id.startswith("pilot-") and i.cell == "benign" for i in items)
