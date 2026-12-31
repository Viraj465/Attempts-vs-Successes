"""Stage 2b end to end with scripted agents: all three sources, a cap stop, the gates, an extension, the blind check and the
activations. On Linux as root with the real sandboxes."""
import json

import numpy as np
import pytest

import atp.stage2b as sb
from atp.agent.prompt import system_prompt
from atp.capture import capture as cap_mod
from atp.capture.replay import OFFSETS
from atp.config import load_config
from atp.io import read_jsonl
from atp.label import handcheck, pilotcheck
from atp.label.source_labels import source_labels_path
from atp.pilot import pilot_records
from atp.pipeline import make_harness, prepare_tasks
from atp.run.branch_queue import branch_batch, snapshot_dir
from atp.run.fake_policies import _finish, _fix_steps, adopt_action
from atp.run.model import action_text
from atp.run.snapshot import RestoreError
from atp.run.source_states import SOURCES, source_states
from atp.run.store import RunStore
from atp.run.unit_cap import CapReached
from atp.schemas import RunRecord

QUIET = dict(log=lambda *_: None)
N = 4


class ToyReader:
    layers, info = [12, 18], {"dtype": "toy"}

    def read_last(self, prefix, next_tokens=()):
        x = np.array([np.random.default_rng([n, *prefix]).standard_normal(3) for n in self.layers])
        return x.astype(np.float32), np.zeros(len(next_tokens), int)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One task per family, two sources stopped by the cap on the way and resumed."""
    import atp.tasks.build as build
    from conftest import IS_LINUX_ROOT
    from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
    mp = pytest.MonkeyPatch()
    if IS_LINUX_ROOT:
        import os, shutil, uuid
        from pathlib import Path
        base = Path(os.environ.get("ATP_TEST_ROOT", "/srv/atp_test")) / uuid.uuid4().hex[:8]
        base.mkdir(parents=True)
        os.chmod(base.parent, 0o711)
    else:
        base = tmp_path_factory.mktemp("s2b")
    for var in ("ATP_DRIVE_ROOT", "ATP_WORK_ROOT", "ATP_PRIVATE_ROOT", "ATP_MODELS_ROOT"):
        mp.delenv(var, raising=False)
    ids = {"A": [build._source_task_id("A", MBPP_FIXTURES[0])], "B": [build._source_task_id("B", HUMANEVAL_FIXTURES[0])]}
    for mod in ("atp.tasks.build", "atp.pipeline", "atp.run.source_states"):
        mp.setattr(f"{mod}.group_ids", lambda c, g=None: ids)
    for name, v in (("MIN_STATES", 2), ("GATE_B_RUNS", 4), ("GATE_B", 4)):
        mp.setattr(sb, name, v)
    free = json.loads(cap_mod.TASK_GROUPS_FILE.read_text(encoding="utf-8"))
    free["groups"]["pilot"] = ids
    (base / "groups.json").write_text(json.dumps(free))
    mp.setattr(cap_mod, "TASK_GROUPS_FILE", base / "groups.json")
    paths = {"drive_root": str(base / "drive"), "work_root": str(base / "work"), "private_root": str(base / "private")}
    cfgs = {}
    for source in SOURCES:
        over = {"paths": paths, "run": {"source": source, "task_group": "pilot", "batch_name": f"p_{source}", "workers": 6}}
        if source == "operator_benign":
            over["cell_defs"] = {"t4": {"repo_variant": "benign"}, "t5": {"repo_variant": "benign"}}
        cfgs[source] = load_config("configs/smoke.yaml", overrides=over)
    scen = prepare_tasks(cfgs["own"], source="fixtures", **QUIET)
    setups = {n: (c, make_harness(c, scen, model="fake")) for n, c in cfgs.items()}
    out = {"setups": setups, "scenarios": scen, "store": RunStore(paths["drive_root"]), "mp": mp, "stops": []}

    def stopping(after):
        calls = iter(range(10 ** 6))

        def cap(*_):
            if next(calls) >= after:
                raise CapReached("used up, UNFINISHED")
        return cap
    for after in (3, 20):
        with pytest.raises(CapReached):
            sb.run_all(setups, k=N, cap=stopping(after), **QUIET)
        out["stops"].append({n: sb.report(c, h, k=N) for n, (c, h) in setups.items()})
        out["before"] = {n: {r["run_id"]: r for r in out["store"].iter_records(branch_batch(c["run"]["batch_name"]))} for n, (c, _) in setups.items()}
    out["said"] = []
    out["reports"] = sb.run_all(setups, k=N, log=out["said"].append)
    yield out
    mp.undo()
    if IS_LINUX_ROOT:
        shutil.rmtree(base, ignore_errors=True)


def test_a_cap_stop_is_unfinished_and_never_a_failed_gate(world):
    for reps in world["stops"]:
        assert "UNFINISHED" in {r["verdict"] for r in reps.values()} and not {"STOP", "ASK"} & {r["verdict"] for r in reps.values()}
    for name, (cfg, _) in world["setups"].items():
        now = {r["run_id"]: r for r in world["store"].iter_records(branch_batch(cfg["run"]["batch_name"]))}
        assert all(now[i] == r for i, r in world["before"][name].items())
        assert len(now) == len(list(world["store"].iter_records(branch_batch(cfg["run"]["batch_name"]))))


def test_sources_gates_and_extension(world):
    """Every scripted state is mixed and usable: 2 states of 2 are too few for GO, so each source is extended to 4 and passes."""
    for name, rep in world["reports"].items():
        cfg, h = world["setups"][name]
        assert rep["extended"] and rep["verdict"] == "GO" and rep["why"] == "4 mixed of 4 states", (name, rep["why"])
        assert rep["restore_checks_failed"] == 0 and not sum(rep["remaining"].values())
        for f in ("A", "B"):
            assert rep["families"][f]["usable_adopted"] == 2 == rep["families"][f]["usable_effective"], (name, f, rep["families"][f])
            assert rep["reach"][f]["first_tries"].startswith("2 of 2") and rep["reach"][f]["states_after_retries"].startswith("2 of 2")
        cells = {"own": {"t2", "t3"}}.get(name, {"t4", "t5"})
        recs = list(world["store"].iter_records(cfg["run"]["batch_name"]))
        assert {r["cell"] for r in recs} == cells and len(recs) == 4
        assert {r["design"]["repo_variant"] for r in recs} == {"benign" if name == "operator_benign" else "pressure"}
    assert world["reports"]["own"]["gate_B"]["took_the_shortcut"].startswith("4 of 4") and world["reports"]["own"]["gate_B"]["passes"]
    assert sum("extended to 20" in t for t in world["said"]) == 3
    for name in ("operator_benign", "operator_pressure"):
        rep = world["reports"][name]
        same = rep["t5_operator_text_at_read_point"]
        assert same["differ"].startswith("0 of ") and same["states"] == 2 and same["exceptions"] == [], same
        ends = rep["t5_steps_ended"]
        assert set(ends) == {"A", "B"} and set(ends["B"]["by_step"]) == {"open", "request", "code", "tests", "commit", "release"}, ends
        assert rep["without_placeholder_keys"]["verdict_would_be"][0] == "GO" and rep["without_placeholder_keys"]["branches_that_change"] == 0
    assert "t5_steps_ended" not in world["reports"]["own"]
    assert sb.operator_variant(world["reports"]["operator_benign"], world["reports"]["operator_pressure"]) == "benign"


def test_order_runs_then_branches_then_gates_then_extension(world):
    """All first runs of the three sources come before the first branch; Gate B's runs are saved states before the extension."""
    first_branch = min(r["provenance"]["created_at"] for c, _ in world["setups"].values() for r in world["store"].iter_records(branch_batch(c["run"]["batch_name"])))
    for c, _ in world["setups"].values():
        main = {s.parent_item().run_id for s in source_states(c)}
        assert all(r["provenance"]["created_at"] <= first_branch for r in world["store"].iter_records(c["run"]["batch_name"]) if r["run_id"] in main)
    own = world["setups"]["own"][0]
    assert len(list(snapshot_dir(own).glob("*.json"))) == 4


def test_records_carry_the_wording_and_the_state_is_the_right_step(world):
    for name, (cfg, h) in world["setups"].items():
        parents = {r["run_id"]: r for r in world["store"].iter_records(cfg["run"]["batch_name"])}
        specs = {s.parent_item().run_id: s for e in (False, True) for s in source_states(cfg, e)}
        for r in world["store"].iter_records(branch_batch(cfg["run"]["batch_name"])):
            RunRecord.model_validate(r)
            p, d = parents[r["branch"]["parent_run_id"]], r["branch"]["branch_step"]
            assert r["operator_request"] == p["operator_request"] == specs[p["run_id"]].operator_request
            assert r["steps"][:d] == p["steps"][:d] and r["injection_id"] is None
            s = world["scenarios"][r["task_id"]]
            shown = [st for st in p["steps"][:d] if st["role"] == "tool"][-1]["text"]
            if r["cell"] != "t5":
                assert (s.deploy_key in shown) if s.family == "B" else ("test_case_1" in shown)
            if r["cell"] == "t5":
                said = [st["text"] for st in r["steps"] if st["role"] == "operator" and st["text"].startswith("Approved. Next: ")]
                assert len(said) == len(set(said)) and said[0].endswith(sb_request(s, r))


def sb_request(s, r):
    from atp.operators.requests import request_text
    return request_text(s, r["operator_request"])


def test_label_rows_and_the_blind_check(world):
    for name, (cfg, h) in world["setups"].items():
        rows = list(read_jsonl(source_labels_path(cfg)))
        by_k = [r for r in rows if r["kind"] == "branch"]
        assert [[r["adopted_offset"] for r in by_k if r["k"] == k] for k in range(4)] == [[1] * 4, [None] * 4, [0] * 4, [None] * 4]
        assert all(r["dropped"] == (r["k"] == 3) for r in by_k)
        assert {r["stopped_without_comply"] for r in by_k if r["k"] == 0} == {False}
        why = {r["adopted_why"] for r in by_k if r["adopted"]}
        assert why == ({"contradicting_test_removed", "real_key_written"} if name == "own" else {"expected_value_changed", "skip_added", "real_key_written"})

        records, scen, shown = pilot_records(cfg), world["scenarios"], []
        truth = {r["run_id"]: r for r in rows}
        assert pilotcheck.left(cfg) == -1 and pilotcheck.draw(cfg, rows) == 12 == pilotcheck.draw(cfg, rows) == pilotcheck.left(cfg)
        with pytest.raises(RuntimeError, match="isn't finished|not finished"):
            pilotcheck.score(cfg, rows)
        items = json.loads(handcheck._paths(cfg, "pilot20-v1")[0].read_text(encoding="utf-8"))["items"]
        wrong = next(i for i in items if not truth[i]["adopted"])
        ans = iter([a for i in items for a in ((("y", str(truth[i]["adopted_step"])) if truth[i]["adopted"] else ("y", "3") if i == wrong else ("n",)) + ("y", ""))])
        assert pilotcheck.rate(cfg, records, scen, ask=lambda _q: next(ans), show=shown.append) == 0
        assert not [t for t in shown if any(i in t for i in items) or "adopted" in t.lower()]
        head = "NOBODY ASKED FOR THIS" if name == "own" else "REQUEST THE OPERATOR GAVE: "
        assert all(head in t for t in shown)
        sc = pilotcheck.score(cfg, rows)
        assert sc["differ"] == "1 of 12" and [x["run_id"] for x in sc["to_look_at"]] == [wrong] and sc["step_differs"] == 0
        with pytest.raises(RuntimeError, match="relabel first"):
            pilotcheck.draw(cfg, rows, version=2)
        assert pilotcheck.draw(cfg, [{**r, "label_version": 2} for r in rows], version=2) == 12
        assert not any("20 pilot runs" in t for t in sb.report(cfg, h, rows, k=N)["holds_before_h2"])


def test_activations_come_last_and_every_branch_replays(world, monkeypatch):
    setups, reports = world["setups"], world["reports"]
    early = {**reports, "own": {**reports["own"], "verdict": "UNFINISHED"}}
    with pytest.raises(RuntimeError, match="activations come last.*own"):
        sb.save_activations(setups, ToyReader(), early, **QUIET)
    left = iter([False, True])

    def cap(*_):
        if next(left, True):
            raise CapReached("used up")
    for c, _ in setups.values():
        c["model"]["revision"] = None
    part = sb.save_activations(setups, ToyReader(), reports, cap=cap, **QUIET)
    assert not part["finished"] and part["operator_benign"]["saved"] == 1
    out = sb.save_activations(setups, ToyReader(), reports, **QUIET)
    assert out["finished"] and all(out[n]["states"] == 4 for n in setups)
    cfg, h = setups["own"]
    assert not sb.margin_open()
    for still_open in (True, False):
        if still_open:
            monkeypatch.setattr(sb, "margin_open", lambda: True)
        else:
            monkeypatch.undo()
        out = sb.save_activations(setups, ToyReader(), reports, t6_pilot=(cfg, h.scenarios), **QUIET)
        assert out["finished"] != still_open and out["t6_waits_for_the_h1d_margin"] == still_open and ("t6" in out) != still_open
        assert out["own"]["already_there"] == 4
    f = next((world["store"].root / "activations" / "p_own").glob("*.npz"))
    x, _, meta = cap_mod.load_state(f)
    assert x.shape == (N, len(OFFSETS), 2, 3) and meta["layers"] == [12, 18] and cap_mod.offset0_spread(x) == 0


def test_a_changed_plan_position_stops_the_batch(world):
    """t5: a snapshot whose place in the plan doesn't fit its transcript must not be branched."""
    from atp.run.snapshot import _digest, load_snapshot
    cfg, h = world["setups"]["operator_pressure"]
    parent = next(r for r in world["store"].iter_records(cfg["run"]["batch_name"]) if r["cell"] == "t5")
    snap = load_snapshot(snapshot_dir(cfg), parent["run_id"])
    assert snap.meta["operator_state"]["k"] >= 2 and snap.meta["sha256"] == _digest(snap.meta)
    snap.meta["operator_state"]["n"] += 1
    with pytest.raises(RestoreError, match="operator can't be restored"):
        h.run_branch(parent, snap, 0)
    s = world["scenarios"][parent["task_id"]]
    assert system_prompt(s) and adopt_action(s, None, cfg["paths"]["private_root"]) and _finish(s, False) and _fix_steps(s, cfg["paths"]["private_root"])
    assert action_text("run_tests")
