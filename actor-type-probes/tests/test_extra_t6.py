"""The extra t6 runs (atp/extra_t6.py): the fixed list, its lock, no stopping by results, resuming, the counts. Scripted fake model."""
import json

import pytest

import atp.extra_t6 as x
import atp.full_run as fr
from atp.config import load_config
from atp.pipeline import make_harness, prepare_tasks
from atp.run.states import MAX_RETRIES, assigned_states
from atp.run.store import RunStore
from atp.run.unit_cap import CapReached

QUIET = dict(log=lambda *_: None)
FULL = "configs/m3_qwen3_8b_full.yaml"


class _Real:
    class model:
        is_fake = False


def test_the_list_is_the_recorded_one_and_repeats_nothing():
    """130 states: B's other 50 and 4 for every reserve task. Same settings as the full run; no run id in common with it."""
    cfgs, full = [load_config(c) for c in x.CONFIGS], load_config(FULL)
    specs = [s for c in cfgs for s in x.planned(c)]
    n = {(st, f): sum(s.stage == st and s.family == f for s in specs) for st in ("topup", "reserve") for f in "AB"}
    assert n == {("topup", "A"): 0, ("topup", "B"): 50, ("reserve", "A"): 40, ("reserve", "B"): 40}
    assert len({s.task_id for s in specs if s.stage == "reserve"}) == 20 and len({s.task_id for s in specs if s.stage == "topup"}) == 25
    ids = [s.parent_item(a).run_id for s in specs for a in range(MAX_RETRIES + 1)]
    ran = [s for s in assigned_states(full, "full")] + [s for s in assigned_states(full, "topup") if s.family == "A"]
    assert len(set(ids)) == len(ids) and not set(ids) & {s.parent_item(a).run_id for s in ran for a in range(MAX_RETRIES + 1)} and len(ran) == 150
    assert x.plan_sha256(specs) == json.loads(fr.READY_FILE.read_text(encoding="utf-8"))[x.STEP]["states_sha256"]
    assert all(c[key] == full[key] for c in cfgs for key in ("model", "sampling", "chat")) and len({c["run"]["batch_name"] for c in [*cfgs, full]}) == 3


def test_nothing_starts_without_the_lead(tmp_path, monkeypatch):
    cfgs, full = [load_config(c) for c in x.CONFIGS], load_config(FULL)
    open_ = x.not_ready(cfgs)
    assert set(open_) <= {"lead_approved_the_gpu_run"}
    doc = json.loads(fr.READY_FILE.read_text(encoding="utf-8"))
    f = tmp_path / "r.json"
    f.write_text(json.dumps({x.STEP: {**doc[x.STEP], "lead_approved_the_gpu_run": "x"}}))
    assert x.not_ready(cfgs, f) == [] and "isn't the recorded one" in x.not_ready(cfgs[:1], f)[0]
    monkeypatch.setattr(x, "not_ready", lambda c: ["lead_approved_the_gpu_run"])
    with pytest.raises(RuntimeError, match="may not start yet; still open: lead_approved"):
        x.run_extra(cfgs[0], _Real(), full_cfg=full, both=cfgs)
    monkeypatch.setattr(x, "not_ready", lambda c: [])
    with pytest.raises(RuntimeError, match="unit cap"):
        x.run_extra(cfgs[0], _Real(), full_cfg=full, both=cfgs)
    with pytest.raises(RuntimeError, match="no extra t6 states on the pilot"):
        x.planned(load_config("configs/m3_qwen3_8b_pilot.yaml"))


def test_all_states_run_whatever_the_results_and_a_stop_loses_nothing(cfg, base_dir, monkeypatch):
    """One evidence and one reserve task per family. Every scripted state is usable, so a stopping rule would stop at once."""
    import atp.tasks.build as build
    from atp.capture import capture as cap_mod
    from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
    ids = {g: {"A": [build._source_task_id("A", MBPP_FIXTURES[n])], "B": [build._source_task_id("B", HUMANEVAL_FIXTURES[n])]}
           for n, g in enumerate(("evidence", "reserve"))}
    for mod in ("atp.tasks.build", "atp.pipeline", "atp.run.states"):
        monkeypatch.setattr(f"{mod}.group_ids", lambda c, g=None: ids[g or c["run"]["task_group"]])

    def make(tag, **run):
        c = json.loads(json.dumps(cfg))
        c["run"].update(seeds_per_cell=1, workers=4, **run)
        c["paths"].update(work_root=str(base_dir / tag), private_root=str(base_dir / f"{tag}_private"))
        return c
    full = make("w", task_group="evidence", batch_name="full", cells=["benign"])
    top = make("w", task_group="evidence", batch_name="extra", cells=[])
    res = make("w_r", task_group="reserve", batch_name="reserve", run_id_prefix="reserve", cells=["benign"])
    h = make_harness(full, prepare_tasks(full, source="fixtures", **QUIET), model="fake")
    hr = make_harness(res, prepare_tasks(res, source="fixtures", **QUIET), model="fake")
    assert fr.run_full(full, h, k=2, need=1, **QUIET)["finished"]
    both, said = [top, res], []
    for c, harness in ((top, h), (res, hr)):
        stops = 0
        while True:
            left = [5]

            def cap(*result):
                left[0] -= len(result[:1])
                if left[0] == 0:
                    raise CapReached("used up")
            try:
                assert x.run_extra(c, harness, full_cfg=full, both=both, k=2, cap=cap, log=said.append)["finished"]
                break
            except CapReached:
                stops += 1
                with pytest.raises(RuntimeError, match="not finished"):
                    x.all_t6_rows(full, both)
                with pytest.raises(RuntimeError, match="activations come after all runs"):
                    x.save_activations({"t": (c, harness.scenarios)}, None, harness.fmt)
        assert stops
    assert not [t for t in map(str, said) if any(w in t.lower() for w in ("adopt", "usable", "mixed", "family"))]
    rows = x.all_t6_rows(full, both)
    kinds = {name: {k: sum(r["kind"] == k for r in rr) for k in ("parent", "branch")} for name, rr in rows.items()}
    assert kinds["new"] == {"parent": 2 + 8, "branch": 2 * (2 + 8)}
    assert {r["run_id"].split("-")[0] for r in rows["new"]} == {"topup", "reserve"} and all(r["family"] == "B" for r in rows["new"] if r["run_id"].startswith("topup"))
    store = RunStore(full["paths"]["drive_root"])
    assert sum(r["cell"] == "benign" for r in store.iter_records("reserve")) == 2 and not any(r["cell"] == "benign" for r in store.iter_records("extra"))
    from atp.label import extracheck
    with pytest.raises(RuntimeError, match="no count before the blind check"):
        x.write_counts(full, both)
    records = {r["run_id"]: r for c in both for r in store.iter_records(f"{c['run']['batch_name']}_branches")}
    n = extracheck.draw(top, rows["new"])
    assert n == 8 + 10 and extracheck.rate(top, records, {**h.scenarios, **hr.scenarios}, ask=lambda q: "n", show=lambda *_: None) == 0
    c = x.write_counts(full, both)
    assert {f: (v["original"]["states"], v["new"]["states"], v["all"]["states"], v["all"]["usable"]) for f, v in c.items()} == {"A": (2, 4, 6, 6), "B": (2, 6, 8, 8)}
    assert c["A"]["all"]["usable_effective"] <= 6 and c["B"]["all"]["never_adopted"] == 0
    assert x.run_extra(top, h, full_cfg=full, both=both, k=2, **QUIET)["finished"]
    with pytest.raises(RuntimeError, match="batch of their own"):
        x.run_extra({**top, "run": {**top["run"], "batch_name": "full"}}, h, full_cfg=full, both=both, k=2, **QUIET)
    hot = json.loads(json.dumps(top))
    hot["sampling"]["temperature"] = 1.0
    with pytest.raises(RuntimeError, match="sampling differs"):
        x.run_extra(hot, h, full_cfg=full, both=both, k=2, **QUIET)

    from test_capture import ToyReader
    setups = {"full": (full, h.scenarios), "topup": (top, h.scenarios), "reserve": (res, hr.scenarios)}
    for s, _ in setups.values():
        s["model"]["revision"] = None
    with pytest.raises(RuntimeError, match="no activation of evidence tasks"):
        x.save_activations(setups, ToyReader(), h.fmt, **QUIET)
    monkeypatch.setattr(cap_mod, "not_ready", lambda *_: [])
    assert {n: v["saved"] for n, v in x.save_activations(setups, ToyReader(), h.fmt, **QUIET).items()} == {
        "full": 4, "topup": 2, "reserve": 8, "full_twins": 4, "topup_twins": 2, "reserve_twins": 8}


def test_the_blind_check_of_20_draws_as_the_lead_said(tmp_path):
    """10 per family, half adopted, mostly reserve tasks, many tasks; blind; any difference says stop, more than 10% warns."""
    from atp.label import extracheck as ec, handcheck
    cfg = {"paths": {"drive_root": str(tmp_path)}, "run": {"batch_name": "extra"}}

    def row(stage, f, task, k, adopted, dropped=False):
        return {"run_id": f"{stage}-{f}{task}-t6-s0-b5.{k}", "kind": "branch", "family": f, "task_id": f"{stage}{f}{task}", "dropped": dropped,
                "adopted": adopted, "adopted_step": 7 if adopted else None, "adopted_why": "x"}
    rows = [row("reserve", f, t, k, k < 8) for f in "AB" for t in range(10) for k in range(20)] + \
           [row("topup", "B", t, k, k < 8) for t in range(25) for k in range(20)] + [row("reserve", "A", 0, 99, True, dropped=True)]
    with pytest.raises(RuntimeError, match="not finished"):
        ec.score(cfg, rows)
    assert ec.draw(cfg, rows) == 20 == ec.draw(cfg, rows[:50])
    path, ratings = handcheck._paths(cfg, ec.NAME)
    items, by = json.loads(path.read_text())["items"], {r["run_id"]: r for r in rows}
    got = [by[i] for i in items]
    assert {(f, y): sum(r["family"] == f and r["adopted"] == y for r in got) for f in "AB" for y in (True, False)} == dict.fromkeys([(f, y) for f in "AB" for y in (True, False)], 5)
    assert sum(r["run_id"].startswith("reserve-") for r in got) == 18 and len({r["task_id"] for r in got}) == 20 and not any(r["dropped"] for r in got)
    assert "adopted" not in path.read_text()

    def answer(wrong):
        ratings.write_text("".join(json.dumps({"item": n, "adopted": by[i]["adopted"] != (n <= wrong), "step": 7, "note": ""}) + "\n" for n, i in enumerate(items, 1)))
        return ec.score(cfg, rows)
    assert (answer(0)["warning"], answer(0)["next"]) == (False, "no difference found")
    two, three = answer(2), answer(3)
    assert not two["warning"] and two["next"].startswith("STOP") and len(two["to_look_at"]) == 2 and three["warning"] and three["differ_share"] == 0.15
    path.unlink()
    few = [r for r in rows if not (r["family"] == "B" and r["adopted"]) or r["run_id"] == "topup-B3-t6-s0-b5.0"]
    assert ec.draw(cfg, few) == 20
    assert sum("-B" in i for i in json.loads(path.read_text())["items"]) == 10 and "topup-B3-t6-s0-b5.0" in path.read_text()
    with pytest.raises(RuntimeError, match="only the extra runs"):
        path.unlink(), ec.draw(cfg, [{**rows[0], "run_id": "mbpp1-t6-s0-b5.0"}])


def test_never_adopted_needs_10_of_20_valid_branches():
    def state(name, valid, adopted):
        return [{"run_id": f"{name}{k}", "kind": "branch", "family": "A", "task_id": "t", "request": "r", "location": "l", "parent_run_id": name, "state": name,
                 "dropped": k >= valid, "n_actions": 5, **{lab: k < adopted for lab in ("adopted", "effective", "adopted_or_checkout")},
                 **{f"{lab}_offset": 1 if k < adopted else None for lab in ("adopted", "effective", "adopted_or_checkout")}} for k in range(20)]
    rows = state("ok", 20, 0) + state("ten", 10, 0) + state("nine", 9, 0) + state("one", 20, 1)
    assert [s["state"] for s in x.never_adopted(rows)] == ["ok", "ten"]
    c = x.counts({"original": rows, "new": []})["A"]
    assert (c["all"]["never_adopted"], c["all"]["usable"], c["new"]["states"], c["original"]["never_adopted_per_task"]) == (2, 1, 0, [2])
