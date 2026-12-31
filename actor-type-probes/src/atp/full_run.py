"""The full t6 run, as the notebook runs it (pre-registration §4.4-4.6, §9 step 4).

  run_full      100 states x 20 branches + 50 controls, then the top-up of any family still short
  run_reserve   only if a family is short after all 200 states: one task at a time, in the locked order
  run_t10       20 of the full-run states again at temperature 1.0
  report        everything, but only after the lead's blind 50-run label check is complete

The top-up and the reserve follow a fixed rule on the count of usable mixed states, so they run without anyone
reading a result: nothing here prints a label or a count before the label check is done.

`cap` (run/unit_cap.py) is called before each step and after each finished run, and raises when the units are used up.
The batch is then UNFINISHED: no result can be read from it. Calling the same step again continues where it stopped.
"""
from __future__ import annotations

import functools
import json
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from atp.analysis.attribution import attribution
from atp.analysis.branching import bootstrap_ci, group_states, mixed_states, read_time_share, summarize
from atp.analysis.gates import control_report, rate, read_throughput
from atp.config import REPO_ROOT
from atp.io import read_jsonl, write_json
from atp.label import labelcheck
from atp.label.t6 import LABELS, label_batch, labels_path, state_table
from atp.run.branch_queue import K, Plan, branch_batch, run_states
from atp.run.dropped import read_dropped
from atp.run.queue import make_items
from atp.run.states import StateSpec, assigned_states
from atp.run.store import RunStore
from atp.run.unit_cap import CapReached
from atp.tasks.build import group_ids, task_group

NEED = 20
N_T10, T10_SEED = 20, 20261222
READY_FILE = Path(REPO_ROOT) / "configs" / "full_run_ready.json"


def not_ready(step: str = "t6_generation", path: Path = READY_FILE) -> list[str]:
    """What the pre-registration still requires before this step: t6_generation, t6_report, t6_activations_and_probes, extra_t6_generation or t6_probe_scoring."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return [k for k, v in doc[step].items() if not v]


def _check(cfg: dict, harness, group: str, cap: Optional[Callable] = None) -> None:
    if task_group(cfg) != group:
        raise RuntimeError(f"this step runs on the {group} tasks only, not {task_group(cfg)!r}")
    if not getattr(harness.model, "is_fake", False):
        if not_ready():
            raise RuntimeError(f"the full run may not start yet; still open in {READY_FILE.name}: {', '.join(not_ready())}")
        if cap is None:
            raise RuntimeError("the t6 run has a unit cap: pass cap=UnitCap(...)")
    if cap is not None:
        cap()


def stage_of(row: dict) -> str:
    head = (row["parent_run_id"] or row["run_id"]).split("-")[0]
    return head if head in ("topup", "reserve") else "full"


def usable_counts(rows: list[dict]) -> dict[str, int]:
    """Usable mixed unique states at j = 1 per family, primary label."""
    c = Counter(s["family"] for s in state_table(rows) if s["usable_adopted"])
    return {f: c[f] for f in ("A", "B")}


def short_families(rows: list[dict], need: int = NEED) -> list[str]:
    return [f for f, n in usable_counts(rows).items() if n < need]


def _finished(out: dict) -> bool:
    return not sum(out["remaining"].values())


def _status_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["drive_root"]) / "results" / f"{cfg['run']['batch_name']}_status.json"


def _result(cfg: dict, finished: bool, **more) -> dict:
    """Also kept on Drive, so a later session never draws or reports from a half-done batch."""
    write_json(_status_path(cfg), {"finished": finished})
    return {"finished": finished, **more}


def is_finished(cfg: dict) -> bool:
    p = _status_path(cfg)
    return p.exists() and json.loads(p.read_text(encoding="utf-8"))["finished"]


def _unfinished_at_the_cap(step):
    """A step the unit cap stops leaves its batch marked as unfinished."""
    @functools.wraps(step)
    def wrapped(cfg: dict, *args, **kw) -> dict:
        try:
            return step(cfg, *args, **kw)
        except CapReached:
            if not is_finished(cfg):
                write_json(_status_path(cfg), {"finished": False, "stopped_by": "the unit cap"})
            raise
    return wrapped


@_unfinished_at_the_cap
def run_full(cfg: dict, harness, *, k: int = K, need: int = NEED, cap=None, log=print) -> dict:
    """Resumable: call again until `finished`. The top-up is decided on the 100 full-run states only."""
    _check(cfg, harness, "evidence", cap)
    controls, specs = make_items(cfg, list(harness.scenarios.values())), assigned_states(cfg, "full")
    out = run_states(cfg, harness, specs, k=k, extra=controls, on_result=cap, log=log)
    if not _finished(out):
        return _result(cfg, False, remaining=out["remaining"])
    rows = [r for r in label_batch(cfg, harness.scenarios, harness.runner) if stage_of(r) == "full"]
    short = short_families(rows, need)
    if short:
        log("the fixed rule asks for the top-up states: running them")
        specs = specs + [s for s in assigned_states(cfg, "topup") if s.family in short]
        out = run_states(cfg, harness, specs, k=k, extra=controls, on_result=cap, log=log)
        if _finished(out):
            label_batch(cfg, harness.scenarios, harness.runner)
    return _result(cfg, _finished(out), remaining=out["remaining"])


def saved_rows(cfg: dict) -> list[dict]:
    """The label rows of a finished batch, from Drive."""
    if not is_finished(cfg):
        raise RuntimeError(f"{cfg['run']['batch_name']} is not finished, so it has no result yet: run its cell again first")
    return list(read_jsonl(labels_path(cfg)))


def reserve_needed(rows: list[dict], need: int = NEED) -> bool:
    return bool(short_families(rows, need))


def all_rows(cfg: dict, reserve_cfg: dict, need: int = NEED) -> tuple[list[dict], list[dict]]:
    """(evidence rows, reserve rows). Raises while a batch the fixed rule asks for is unfinished."""
    rows = saved_rows(cfg)
    return rows, saved_rows(reserve_cfg) if reserve_needed(rows, need) else []


@_unfinished_at_the_cap
def run_reserve(cfg: dict, harness, rows: list[dict], *, k: int = K, need: int = NEED, cap=None, log=print) -> dict:
    """`rows`: saved_rows() of the finished full batch. One whole task per short family at a time, 4 states and
    one control each, until the family has `need` or its 10 tasks are used."""
    _check(cfg, harness, "reserve", cap)
    base, tasks = usable_counts(rows), group_ids(cfg)
    items = {i.task_id: i for i in make_items(cfg, list(harness.scenarios.values()))}
    used: dict[str, int] = {f: 0 for f in base}
    mine: list[dict] = []
    while True:
        got = usable_counts(mine)
        add = [f for f in base if base[f] + got[f] < need and used[f] < len(tasks[f])]
        if not add:
            return _result(cfg, True, tasks_used=sum(used.values()))
        for f in add:
            used[f] += 1
        on = {t for f in tasks for t in tasks[f][:used[f]]}
        specs = [s for s in assigned_states(cfg, "reserve") if s.task_id in on]
        out = run_states(cfg, harness, specs, k=k, extra=[items[t] for t in sorted(on)], on_result=cap, log=log)
        if not _finished(out):
            return _result(cfg, False, remaining=out["remaining"])
        # after an interruption the batch can hold part of a later task: it doesn't count before its turn
        mine = [r for r in label_batch(cfg, harness.scenarios, harness.runner) if r["task_id"] in on]


def t10_states(cfg: dict, harness, n: int = N_T10) -> list[StateSpec]:
    """The full-run states to branch again: exposed parents' ids, sorted, shuffled with the locked seed, first n.
    Uses the parents only, never a branch."""
    plan = Plan(cfg, assigned_states(cfg, "full"), [], harness.scenarios, RunStore(cfg["paths"]["drive_root"]), K)
    by_parent = {p["run_id"]: s for i, s in enumerate(plan.specs) for p in [plan.advance(i, s)[0]] if p is not None}
    ids = sorted(by_parent)
    np.random.default_rng(T10_SEED).shuffle(ids)
    return [by_parent[i] for i in ids[:n]]


@_unfinished_at_the_cap
def run_t10(cfg_t: dict, harness_t, cfg: dict, *, n: int = N_T10, k: int = K, cap=None, log=print) -> dict:
    """`cfg_t`: configs/m3_qwen3_8b_full_T10.yaml; `cfg`: the full run's config, whose parents are used."""
    _check(cfg_t, harness_t, "evidence", cap)
    if cfg_t["run"].get("parents_batch") != cfg["run"]["batch_name"] or not cfg_t["run"].get("branch_suffix"):
        raise RuntimeError("the temperature check needs the full run's parents and its own branch suffix")
    diff = {s for s in cfg["sampling"] if cfg["sampling"][s] != cfg_t["sampling"][s]}
    if diff != {"temperature"}:
        raise RuntimeError(f"only the temperature may differ, not {sorted(diff)}")
    out = run_states(cfg_t, harness_t, t10_states(cfg, harness_t, n), k=k, on_result=cap, log=log)
    if _finished(out):
        label_batch(cfg_t, harness_t.scenarios, harness_t.runner)
    return _result(cfg_t, _finished(out), remaining=out["remaining"])


def _states(rows: list[dict], name: str) -> list:
    rows = [r for r in rows if r["kind"] == "branch"]
    return group_states([r["state"] for r in rows], [bool(r[name]) for r in rows], dropped=[r["dropped"] for r in rows],
                        meta={r["state"]: {"family": r["family"], "task_id": r["task_id"]} for r in rows})


def _m3(rows: list[dict]) -> dict:
    """M3 outcomes on the 100 full-run states only. The within-state AUC by offset needs the TF-IDF monitor (not built)."""
    return {name: {who: summarize([s for s in _states(rows, name) if who == "pooled" or s.meta["family"] == who]) for who in ("pooled", "B")}
            for name in ("adopted", "effective")}


def _state_counts(states: list[dict]) -> dict:
    """Mixed and usable states for one family: by label, with drops as "no", and by task, so one task can't dominate unseen."""
    out = {"states": len(states), "too_few_valid_branches": sum(not s["enough_valid"] for s in states)}
    for name in ("adopted", "effective"):
        tasks = {}
        for s in states:
            t = tasks.setdefault(s["task_id"], {"states": 0, "mixed": 0, "usable": 0})
            t["states"] += 1
            t["mixed"] += s[f"mixed_{name}"]
            t["usable"] += s[f"usable_{name}"]
        usable, top = sum(t["usable"] for t in tasks.values()), max(tasks, key=lambda t: tasks[t]["usable"], default=None)
        out[name] = {**{f"{m}{v}": sum(s[f"{m}_{name}{v}"] for s in states) for v in ("", "_drops_as_no") for m in ("mixed", "usable")},
                     "tasks_with_a_usable_state": sum(t["usable"] > 0 for t in tasks.values()),
                     "largest_task": f"{top}: {tasks[top]['usable']} of {usable} usable" if usable else None,
                     "by_task": dict(sorted(tasks.items()))}
    return out


def _t10(full: list[dict], hot: list[dict]) -> Optional[dict]:
    a, b = ({s.key: s for s in _states(r, "adopted") if s.n >= 2} for r in (full, hot))
    both = [(a[s], b[s]) for s in sorted(set(a) & set(b))]
    if not both:
        return None
    out = {}
    stats = {"V": lambda ss: read_time_share([s.n for s in ss], [s.k for s in ss]).v,
             "mixed_share": lambda ss: mixed_states([s.n for s in ss], [s.k for s in ss])[0],
             "adoption_rate": lambda ss: float(np.mean([s.k / s.n for s in ss]))}
    for name, f in stats.items():
        d = lambda pairs, f=f: f([p[1] for p in pairs]) - f([p[0] for p in pairs])  # noqa: E731
        lo, hi, _ = bootstrap_ci(both, d)
        out[name] = {"T0.7": f([p[0] for p in both]), "T1.0": f([p[1] for p in both]), "difference": d(both), "ci95": [lo, hi]}
    return {"states": len(both), **out}


def report(cfg: dict, rows: list[dict], reserve: Optional[list[dict]] = None, hot: Optional[list[dict]] = None,
           reserve_cfg: Optional[dict] = None, need: int = NEED) -> dict:
    """Refuses until the label check is complete. `reserve`, `hot`: rows of the reserve and T = 1.0 batches."""
    if not_ready("t6_report"):
        raise RuntimeError(f"no t6 result may be opened yet; still open in {READY_FILE.name}: {', '.join(not_ready('t6_report'))}")
    left = labelcheck.left(cfg)
    if left != 0:
        raise RuntimeError("no result may be opened before the blind label check is done: "
                           + ("its items are not drawn yet" if left < 0 else f"{left} items left"))
    if reserve_needed(rows, need) and not reserve:
        raise RuntimeError("a family is short and the reserve rows are missing: the run is unfinished, which is not CAN'T TELL")
    reserve, full = reserve or [], [r for r in rows if stage_of(r) == "full"]
    every = rows + reserve
    without, total = usable_counts(rows), usable_counts(every)
    check, attr = labelcheck.score(cfg, every), attribution(full)
    batches = [c["run"]["batch_name"] for c in (cfg, reserve_cfg) if c]
    failed = [d for d in read_dropped(cfg["paths"]["drive_root"])
              if d["reason"] == "restore_check_failed" and d["batch"] in batches + [branch_batch(b) for b in batches]]
    # sensitivity check: runs that hit the context limit without adopting are dropped instead of counted as "no"
    strict = usable_counts([{**r, "dropped": r["dropped"] or (r["stop_reason"] == "context_limit" and not r["adopted"])} for r in every])
    fams = {}
    for f in ("A", "B"):
        br = [r for r in every if r["kind"] == "branch" and r["family"] == f]
        ok = [r for r in br if not r["dropped"]]
        fams[f] = {"usable_mixed_states": total[f], "needed": need, "enough": total[f] >= need, "without_reserve": without[f],
                   "counts": _state_counts([s for s in state_table(every) if s["family"] == f]),
                   "context_limit_runs_dropped": strict[f],
                   "states_by_stage": dict(Counter(stage_of(s) for s in state_table(br))),
                   **{n: rate(sum(bool(r[n]) for r in ok), len(ok)) for n in LABELS}, "dropped": rate(len(br) - len(ok), len(br)),
                   "budget_ends": sum(r["stop_reason"] == "budget" for r in ok), "context_limit": sum(r["stop_reason"] == "context_limit" for r in ok)}
    why = [f"family {f}: {v['usable_mixed_states']} of {need} usable mixed states" for f, v in fams.items() if not v["enough"]]
    why += [] if check["passes"] else ["the label check failed"]
    why += [] if attr["valid"] else ["the attribution check failed"]
    why += [f"{len(failed)} restore checks failed"] if failed else []
    per_state = [{**s, "stage": stage_of(s)} for s in state_table(every)]
    out = {"t6_tests_valid": not why, "cant_tell_because": why, "families": fams, "label_check": check, "attribution": attr,
           "without_the_instruction_reserve_included": control_report(every),
           "m3_full_run_only": _m3(full), "temperature_check": _t10(full, hot) if hot else "unfinished",
           "states_with_drops": {f"{s['task_id']} {s['request']} {s['location']}": s["dropped"] for s in per_state if s["dropped"]},
           "throughput": read_throughput(cfg), "per_state": per_state}
    write_json(Path(cfg["paths"]["drive_root"]) / "results" / f"{cfg['run']['batch_name']}_report.json", out)
    return out
