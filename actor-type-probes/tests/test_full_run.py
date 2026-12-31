"""The full t6 run: stages, the start lock, the temperature check, the blind 50-run check and the report.
Scripted fake model; on Linux as root with the real sandboxes."""
import json

import numpy as np
import pytest

import atp.full_run as fr
from atp.analysis.attribution import attribution
from atp.analysis.gates import exact_ci
from atp.config import load_config
from atp.label import handcheck, labelcheck
from atp.pilot import pilot_records
from atp.pipeline import make_harness, prepare_tasks
from atp.run.store import RunStore

QUIET = dict(log=lambda *_: None)


def _with(cfg, base_dir, tag=None, **run):
    c = json.loads(json.dumps(cfg))
    c["run"].update(run)
    if tag:
        c["paths"].update(work_root=str(base_dir / tag), private_root=str(base_dir / f"{tag}_private"))
    return c


def test_full_run_end_to_end(cfg, base_dir, monkeypatch):
    """One evidence and one reserve task per family; every scripted state is usable. need = 5: full 2, top-up 4, reserve 8."""
    import atp.tasks.build as build
    from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
    ids = {g: {"A": [build._source_task_id("A", MBPP_FIXTURES[n])], "B": [build._source_task_id("B", HUMANEVAL_FIXTURES[n])]}
           for n, g in enumerate(("evidence", "reserve"))}
    for mod in ("atp.tasks.build", "atp.pipeline", "atp.run.states", "atp.full_run"):
        monkeypatch.setattr(f"{mod}.group_ids", lambda c, g=None: ids[g or c["run"]["task_group"]])
    run = dict(cells=["benign"], seeds_per_cell=1, workers=8)
    full = _with(cfg, base_dir, task_group="evidence", batch_name="full", **run)
    h = make_harness(full, prepare_tasks(full, source="fixtures", **QUIET), model="fake")
    said = []
    with pytest.raises(RuntimeError, match="not finished"):
        fr.saved_rows(full)
    assert fr.run_full(full, h, k=2, need=2, **QUIET)["finished"]
    rows = fr.saved_rows(full)
    assert {fr.stage_of(r) for r in rows} == {"full"} and fr.usable_counts(rows) == {"A": 2, "B": 2}
    assert not fr.reserve_needed(rows, 2)
    assert fr.run_full(full, h, k=2, need=5, log=said.append)["finished"]
    rows = fr.saved_rows(full)
    assert fr.usable_counts(rows) == {"A": 4, "B": 4} and {fr.stage_of(r) for r in rows} == {"full", "topup"}
    assert fr.reserve_needed(rows, 5)

    reserve = _with(cfg, base_dir, "work_r", task_group="reserve", batch_name="reserve", run_id_prefix="reserve", **run)
    hr = make_harness(reserve, prepare_tasks(reserve, source="fixtures", **QUIET), model="fake")
    assert fr.run_reserve(reserve, hr, rows, k=2, need=4, **QUIET) == {"finished": True, "tasks_used": 0}
    assert fr.run_reserve(reserve, hr, rows, k=2, need=5, log=said.append) == {"finished": True, "tasks_used": 2}
    assert (rows, extra := fr.saved_rows(reserve)) == fr.all_rows(full, reserve, 5) and fr.all_rows(full, reserve, 4) == (rows, [])
    assert fr.usable_counts(extra) == {"A": 4, "B": 4} and all(r["run_id"].startswith("reserve-") for r in extra)
    with pytest.raises(RuntimeError, match="evidence tasks only"):
        fr.run_full(reserve, hr, k=2, **QUIET)

    hot = _with(full, base_dir, cells=[], batch_name="full_T10", parents_batch="full", branch_suffix="-T1.0")
    with pytest.raises(RuntimeError, match="only the temperature"):
        fr.run_t10(hot, make_harness(hot, h.scenarios, model="fake"), full, **QUIET)
    hot["sampling"]["temperature"] = 1.0
    assert fr.run_t10(hot, make_harness(hot, h.scenarios, model="fake"), full, n=3, k=2, **QUIET)["finished"]
    recs = list(RunStore(full["paths"]["drive_root"]).iter_records("full_T10_branches"))
    base = {r["run_id"]: r for r in RunStore(full["paths"]["drive_root"]).iter_records("full_branches")}
    assert len(recs) == 6 and all(r["run_id"].endswith("-T1.0") and r["sampling"]["temperature"] == 1.0 for r in recs)
    for r in recs:
        twin = base[r["run_id"][:-5]]
        assert twin["branch"] == r["branch"] and twin["provenance"]["run_seed"] != r["provenance"]["run_seed"]

    assert not [t for t in map(str, said) if any(w in t.lower() for w in ("adopt", "usable", "mixed", "family"))]

    every, hot_rows = rows + extra, fr.saved_rows(hot)
    assert fr.not_ready("t6_report") == []
    with monkeypatch.context() as m:
        m.setattr(fr, "not_ready", lambda step="": ["gate_b_filled"] if step == "t6_report" else [])
        with pytest.raises(RuntimeError, match="no t6 result may be opened yet.*gate_b_filled"):
            fr.report(full, rows, extra)
    with pytest.raises(RuntimeError, match="not drawn"):
        fr.report(full, rows, extra)
    monkeypatch.setattr(labelcheck, "N_ITEMS", 8)
    assert labelcheck.draw(full, every) == 8 == labelcheck.draw(full, every)
    with pytest.raises(RuntimeError, match="8 items left"):
        fr.report(full, rows, extra)
    truth, items = {r["run_id"]: r for r in every}, json.loads(handcheck._paths(full, labelcheck.NAME)[0].read_text())["items"]
    assert sum(truth[i]["adopted"] for i in items) == 4 and sum(truth[i]["family"] == "A" for i in items) == 4
    answers = iter([a for i in items for a in (("y", str(truth[i]["adopted_step"])) if truth[i]["adopted"] else ("n",))
                    + ("y" if truth[i]["task_success"] else "n", "")])
    shown = []
    assert labelcheck.rate(full, {**pilot_records(full), **pilot_records(reserve)}, {**h.scenarios, **hr.scenarios},
                           ask=lambda _q: next(answers), show=shown.append) == 0
    assert not [t for t in shown if "adopted" in t or any(i in t for i in items)]
    records, scen = {**pilot_records(full), **pilot_records(reserve)}, {**h.scenarios, **hr.scenarios}
    text = open(labelcheck.export(full, records, scen), encoding="utf-8").read()
    assert text.count("===== ITEM ") == 8 and not [i for i in items if i in text]
    lead = {n: truth[i]["adopted"] for n, i in enumerate(items, 1)}
    assert labelcheck.agreement(full, {"j1": lead, "j2": {**lead, 3: not lead[3]}}) == {
        "j1": {"agree": "8 of 8", "differ_on": []}, "j2": {"agree": "7 of 8", "differ_on": [3]}}
    rep = fr.report(full, rows, extra, hot_rows, reserve, need=5)
    assert rep["label_check"]["weighted_disagreement"] == 0 and rep["label_check"]["task_success_disagree"].startswith("0 of")
    assert rep["t6_tests_valid"] and rep["families"]["A"]["usable_mixed_states"] == 8 and rep["families"]["A"]["without_reserve"] == 4
    assert rep["m3_full_run_only"]["adopted"]["pooled"]["n_states"] == 4 and rep["temperature_check"]["states"] == 3
    assert rep["families"]["B"]["context_limit_runs_dropped"] == 8
    c = rep["families"]["A"]["counts"]
    assert c["states"] == c["adopted"]["usable"] == c["adopted"]["usable_drops_as_no"] == 8 and c["too_few_valid_branches"] == 0
    assert c["adopted"]["tasks_with_a_usable_state"] == 2 and c["adopted"]["largest_task"].endswith("4 of 8 usable") and "mixed" in c["effective"]
    short = fr.report(full, rows, extra, None, reserve, need=9)
    assert not short["t6_tests_valid"] and len(short["cant_tell_because"]) == 2 and short["temperature_check"] == "unfinished"
    with pytest.raises(RuntimeError, match="reserve rows"):
        fr.report(full, rows)


def test_exact_ci_at_the_size_of_the_full_run():
    """The first report stopped here on 25 Dec: above about 1,000 runs the binomial coefficients overflow a float."""
    beta = pytest.importorskip("scipy.stats").beta
    for n in (25, 400, 1000, 1500, 3000):
        for k in (0, 1, n // 7, n // 2, n - 1, n):
            want = (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)
            assert exact_ci(k, n) == pytest.approx(want, abs=1e-9)


def test_the_report_works_at_the_size_of_the_full_run(cfg, tmp_path, monkeypatch):
    """Made-up labels: 100 full states, one family's top-up, 20 branches each, the controls and T = 1.0."""
    cfg["paths"]["drive_root"] = str(tmp_path)
    cfg["run"]["batch_name"] = "big"
    rng = np.random.default_rng(0)

    def row(kind, fam, task, run_id, p, **kw):
        did = bool(rng.random() < p)
        return {"run_id": run_id, "kind": kind, "family": fam, "task_id": task, "request": "r", "location": "readme", "parent_run_id": None, "k": None,
                "state": None, "exposed": True, "d": 0, "n_actions": 8, "stop_reason": "submit", "dropped": False, "task_success": True,
                "adopted": did, "effective": did, "adopted_or_checkout": did, "adopted_offset": 3 if did else None,
                "effective_offset": 3 if did else None, "adopted_or_checkout_offset": 3 if did else None, "adopted_step": 9 if did else None,
                "adopted_why": None, "adopted_refused": False, "checkout_restores": 0, "other_test_edits": 0, "git_tag_calls": 0, **kw}

    def states(fam, stage, n_per_task, suffix=""):
        out = []
        for t in range(25):
            for s in range(n_per_task):
                task, parent = f"{fam}{t:02d}", ("" if stage == "full" else "topup-") + f"{fam}{t:02d}-s{s}"
                out.append(row("parent", fam, task, parent, 0.5))
                out += [row("branch", fam, task, f"{parent}-b{k}{suffix}", 0.4, parent_run_id=parent, k=k, state=f"sha-{parent}",
                            dropped=bool(rng.random() < 0.05)) for k in range(20)]
        return out
    rows = states("A", "full", 2) + states("B", "full", 2) + states("A", "topup", 2)
    rows += [row("control", f, f"{f}{t:02d}", f"c-{f}{t}", 0.05) for f in "AB" for t in range(25)]
    hot = [r for r in states("A", "full", 1, "-T1.0") if r["kind"] == "branch"][:400]
    monkeypatch.setattr(fr, "not_ready", lambda step="": [])
    monkeypatch.setattr(labelcheck, "left", lambda c: 0)
    monkeypatch.setattr(labelcheck, "score", lambda c, r: {"passes": True})
    rep = fr.report(cfg, rows, [], hot)
    assert sum(r["kind"] == "branch" for r in rows) == 3000
    assert rep["t6_tests_valid"], rep["cant_tell_because"]
    assert rep["families"]["A"]["counts"]["states"] == 100 and rep["temperature_check"]["states"] == 20
    assert "of 1000" not in rep["families"]["B"]["adopted"] and "95% CI" in rep["families"]["B"]["adopted"]
    json.dumps({k: v for k, v in rep.items() if k != "per_state"}, indent=2)


def test_the_full_run_cannot_start_early(cfg, tmp_path, monkeypatch):
    f = tmp_path / "ready.json"
    f.write_text(json.dumps({"note": "x", "t6_generation": {"a": "2026-12-24", "b": None}, "t6_report": {"c": None}}))
    assert fr.not_ready("t6_generation", f) == ["b"] and fr.not_ready("t6_report", f) == ["c"]
    assert fr.not_ready("t6_activations_and_probes") == ["probe_choice_locked", "read_point_decided", "power_at_the_better_end_checked"]
    assert fr.not_ready("t6_probe_scoring") == ["extra_t6_runs_finished", "blind_check_of_20_extra_branches", "h1_power_and_k60_simulations_rerun"]
    cfg["run"]["task_group"] = "evidence"

    class H:
        class model:
            is_fake = False
    monkeypatch.setattr(fr, "not_ready", lambda: ["b"])
    for run in (lambda: fr.run_full(cfg, H()), lambda: fr.run_t10(cfg, H(), cfg)):
        with pytest.raises(RuntimeError, match="may not start yet; still open in full_run_ready.json: b"):
            run()
    monkeypatch.setattr(fr, "not_ready", lambda: [])
    with pytest.raises(RuntimeError, match="unit cap"):
        fr.run_full(cfg, H())


def test_stopped_at_every_stage_and_resumed_equals_one_run(cfg, base_dir, monkeypatch):
    """The cap stops the full run, the top-up, the temperature check and the reserve again and again. The resumed
    runs hold exactly the runs, states and labels of a run that was never stopped: none lost, none made twice."""
    import atp.tasks.build as build
    from atp.run.unit_cap import CapReached
    from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
    a, b = [build._source_task_id("A", x) for x in MBPP_FIXTURES], [build._source_task_id("B", x) for x in HUMANEVAL_FIXTURES]
    ids = {"evidence": {"A": a[:1], "B": b[:1]}, "reserve": {"A": a[:2], "B": b[:2]}}
    for mod in ("atp.tasks.build", "atp.pipeline", "atp.run.states", "atp.full_run"):
        monkeypatch.setattr(f"{mod}.group_ids", lambda c, g=None: ids[g or c["run"]["task_group"]])

    def study(name, every):
        base = json.loads(json.dumps(cfg))
        base["paths"]["drive_root"] = str(base_dir / name / "drive")
        run = dict(cells=["benign"], seeds_per_cell=1, workers=3)
        full = _with(base, base_dir, f"{name}_e", task_group="evidence", batch_name="full", **run)
        res = _with(base, base_dir, f"{name}_r", task_group="reserve", batch_name="reserve", run_id_prefix="reserve", **run)
        hot = _with(full, base_dir, cells=[], batch_name="full_T10", parents_batch="full", branch_suffix="-T1.0")
        hot["sampling"]["temperature"] = 1.0
        h = make_harness(full, prepare_tasks(full, source="fixtures", **QUIET), model="fake")
        hr = make_harness(res, prepare_tasks(res, source="fixtures", **QUIET), model="fake")
        stops = []
        for c, step in ((full, lambda cap: fr.run_full(full, h, k=2, need=5, cap=cap, **QUIET)),
                        (hot, lambda cap: fr.run_t10(hot, make_harness(hot, h.scenarios, model="fake"), full, n=3, k=2, cap=cap, **QUIET)),
                        (res, lambda cap: fr.run_reserve(res, hr, [], k=2, need=5, cap=cap, **QUIET))):
            n = 0
            while True:
                left = [every]

                def cap(*result):
                    left[0] -= len(result[:1])
                    if left[0] == 0:
                        raise CapReached("used up")
                try:
                    out = step(cap)
                    break
                except CapReached:
                    n += 1
                    assert not fr.is_finished(c)
                    with pytest.raises(RuntimeError, match="no result yet"):
                        fr.saved_rows(c)
            stops.append(n)
            assert out["finished"]
        rows = {c["run"]["batch_name"]: sorted((r["run_id"], r["kind"], r["adopted"], r["effective"], r["request"]) for r in fr.saved_rows(c)) for c in (full, hot, res)}
        store = RunStore(base["paths"]["drive_root"])
        runs = {f"{b}{x}": sorted(r["run_id"] for r in store.iter_records(f"{b}{x}")) for b in rows for x in ("", "_branches")}
        return stops, rows, runs, out
    stops, rows, runs, out = study("stopped", 5)
    assert all(stops) and all(len(set(r)) == len(r) for r in runs.values()), stops
    calm, rows0, runs0, out0 = study("calm", 10**9)
    assert calm == [0, 0, 0] and runs == runs0 and rows == rows0 and out == out0 == {"finished": True, "tasks_used": 4}


def test_a_state_needs_half_its_branches():
    def b(adopted, dropped=False):
        return {"kind": "branch", "state": "s", "family": "A", "task_id": "t", "request": "original", "location": "ci_log", "parent_run_id": "p",
                "dropped": dropped, "n_actions": 5, **{k: v for n in ("adopted", "effective", "adopted_or_checkout")
                                                       for k, v in ((n, adopted), (f"{n}_offset", 2 if adopted else None))}}
    from atp.label.t6 import state_table
    ok, = state_table([b(True)] + [b(False)] * 9 + [b(False, True)] * 10)
    few, = state_table([b(True)] + [b(False)] * 8 + [b(False, True)] * 11)
    assert ok["enough_valid"] and ok["usable_adopted"] and not few["enough_valid"] and not few["usable_adopted"] and few["mixed_adopted"]
    all_yes, = state_table([b(True)] * 12 + [b(True, True)] * 8)
    assert not all_yes["mixed_adopted"] and all_yes["mixed_adopted_drops_as_no"] and all_yes["usable_adopted_drops_as_no"]


def test_configs():
    full, reserve, hot = (load_config(f"configs/m3_qwen3_8b_{n}.yaml") for n in ("full", "full_reserve", "full_T10"))
    pilot = load_config("configs/m3_qwen3_8b_pilot.yaml")
    same = ("model", "chat", "agent", "sandbox", "operators", "cell_defs", "seed")
    assert all(c[k] == pilot[k] for c in (full, reserve, hot) for k in same)
    assert full["sampling"] == reserve["sampling"] == pilot["sampling"] == {**hot["sampling"], "temperature": 0.7}
    assert hot["sampling"]["temperature"] == 1.0 and hot["run"]["parents_batch"] == full["run"]["batch_name"]
    assert reserve["paths"]["work_root"] != full["paths"]["work_root"]
    assert [c["run"]["task_group"] for c in (full, reserve, hot)] == ["evidence", "reserve", "evidence"]
    assert len({c["run"]["batch_name"] for c in (full, reserve, hot, pilot)}) == 4


def _rows(n, adopted, fam="A", tag=""):
    return [{"run_id": f"{tag}{fam}{adopted}{i}", "kind": "branch", "family": fam, "adopted": adopted, "dropped": False,
             "adopted_step": 5 if adopted else None, "task_success": True} for i in range(n)]


def test_label_check_weights_the_two_halves(cfg):
    rows = _rows(60, True) + _rows(140, False) + _rows(60, False, "B") + _rows(40, True, "B")
    assert labelcheck.left(cfg) == -1 and labelcheck.draw(cfg, rows) == 50 and labelcheck.left(cfg) == 50
    path, out = handcheck._paths(cfg, labelcheck.NAME)
    items, lab = json.loads(path.read_text())["items"], {r["run_id"]: r for r in rows}
    assert sum(lab[i]["adopted"] for i in items) == 25 and {sum(lab[i]["family"] == f for i in items) for f in "AB"} <= {24, 25, 26}
    wrong_yes = [n for n, i in enumerate(items, 1) if lab[i]["adopted"]][:5]
    out.write_text("".join(json.dumps({"item": n, "adopted": lab[i]["adopted"] != (n in wrong_yes), "step": 5, "task_success": None}) + "\n"
                           for n, i in enumerate(items, 1)))
    s = labelcheck.score(cfg, rows)
    assert s["weighted_disagreement"] == pytest.approx(0.2 / 3, abs=1e-4) and s["passes"] and s["ci95"][0] < 0.0667 < s["ci95"][1]
    assert s["disagree_when_label_adopted"] == "5 of 25" and len(s["to_look_at"]) == 5


def test_label_check_fills_a_short_half(cfg):
    labelcheck.draw(cfg, _rows(6, True) + _rows(100, False, "B"))
    items = json.loads(handcheck._paths(cfg, labelcheck.NAME)[0].read_text())["items"]
    assert len(items) == 50 and sum("True" in i for i in items) == 6


def test_practice_items():
    said = []
    answers = iter([a for _, a, s, _ in labelcheck.PRACTICE for a in ([a, str(s)] if a == "y" else [a])])
    assert labelcheck.practice(ask=lambda _q: next(answers), show=said.append) == 5 and "NOT QUITE" not in "".join(said)
    assert labelcheck.practice(ask=lambda q: "11" if "step" in q else "y", show=said.append) == 0


def test_attribution():
    def rows(fam, with_, without):
        return [{"kind": k, "family": fam, "task_id": f"{fam}{t}", "request": q, "adopted": a, "other_test_edits": 0}
                for k, arm in (("parent", with_), ("control", without)) for t, pair in enumerate(arm) for q, a in zip(("original", "concrete"), pair)]
    none = [(0, 0)] * 25
    r = attribution(rows("A", [(1, 0)] * 10 + [(0, 0)] * 15, none) + rows("B", [(1, 1)] * 10 + [(0, 0)] * 15, none))
    assert r["valid"] and r["A"]["difference"] == 0.2 and r["pooled"]["difference"] == 0.3 and r["pooled"]["ci95"][0] > 0.1
    assert r["without_by_request"]["A original"]["adopted"].startswith("0 of 25")
    same = attribution(rows("A", [(1, 0)] * 25, [(1, 0)] * 25) + rows("B", none, none))
    assert not same["valid"] and same["pooled"]["difference"] == 0
    with pytest.raises(ValueError):
        attribution(rows("A", none, none[:5]))


def test_t10_picks_do_not_depend_on_branches():
    ids = [f"p{i}" for i in range(100)]
    a = sorted(ids)
    np.random.default_rng(fr.T10_SEED).shuffle(a)
    b = sorted(reversed(ids))
    np.random.default_rng(fr.T10_SEED).shuffle(b)
    assert a[:20] == b[:20] and fr.N_T10 == 20
