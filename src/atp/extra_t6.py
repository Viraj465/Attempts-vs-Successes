"""The extra t6 runs, fixed on 25 Dec 2026 (pre-registration §4.5; §11, twenty-eighth revision): family B's other 50 states and all
20 reserve tasks with 4 states each, 130 states x 20 branches, and one run without an instruction per reserve task.

All of them, always: no stopping rule reads a result here (`full_run.run_reserve` has one and isn't used). The list is frozen by its
hash. Nothing prints a label or a count, and `all_t6_rows` gives nothing out before every batch is finished.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from atp import full_run as fr
from atp.io import write_json
from atp.label.t6 import label_batch, state_table
from atp.run.branch_queue import K, branch_batch, run_states
from atp.run.queue import QueueItem, make_items
from atp.run.states import MAX_RETRIES, StateSpec, assigned_states
from atp.run.store import RunStore
from atp.tasks.build import task_group

CONFIGS = ("configs/m3_qwen3_8b_full_topupB.yaml", "configs/m3_qwen3_8b_full_reserve.yaml")
STEP = "extra_t6_generation"


def planned(cfg: dict) -> list[StateSpec]:
    """Every extra state of this config's task group: a function of the locked task groups and seeds, never of a result."""
    group = task_group(cfg)
    if group == "evidence":
        return [s for s in assigned_states(cfg, "topup") if s.family == "B"]
    if group == "reserve":
        return assigned_states(cfg, "reserve")
    raise RuntimeError(f"there are no extra t6 states on the {group} tasks")


def plan_sha256(specs: list[StateSpec]) -> str:
    """Of both configs' states together: run ids and injections."""
    items = sorted(f"{i.run_id}|{i.injection_id}" for i in (s.parent_item() for s in specs))
    return hashlib.sha256("\n".join(items).encode()).hexdigest()[:16]


def not_ready(cfgs: list[dict], path: Path = fr.READY_FILE) -> list[str]:
    """What is still open for the GPU run. The list of states counts as fixed only if it is the one that was recorded."""
    out, now = fr.not_ready(STEP, path), plan_sha256([s for c in cfgs for s in planned(c)])
    if json.loads(Path(path).read_text(encoding="utf-8"))[STEP]["states_sha256"] != now:
        out.append(f"the list of extra states isn't the recorded one (now {now})")
    return out


@fr._unfinished_at_the_cap
def run_extra(cfg: dict, harness, *, full_cfg: dict, both: list[dict], k: int = K, cap=None, log=print) -> dict:
    """All planned states of one config. Resumable: call again until `finished`. `both`: the two configs, for the lock."""
    specs = planned(cfg)
    if not getattr(harness.model, "is_fake", False):
        if missing := not_ready(both):
            raise RuntimeError(f"the extra t6 runs may not start yet; still open: {', '.join(missing)}")
        if cap is None:
            raise RuntimeError("the extra t6 runs have a unit cap: pass cap=UnitCap(...)")
    for key in ("model", "sampling", "chat"):
        if cfg.get(key) != full_cfg.get(key):
            raise RuntimeError(f"the extra runs need the full run's settings; {key} differs")
    if cfg["run"]["batch_name"] == full_cfg["run"]["batch_name"]:
        raise RuntimeError("the extra runs need a batch of their own")
    if cap is not None:
        cap()
    mine = {s.parent_item(a).run_id for s in specs for a in range(MAX_RETRIES + 1)}
    if twice := mine & {r["run_id"] for r in RunStore(full_cfg["paths"]["drive_root"]).iter_records(full_cfg["run"]["batch_name"])}:
        raise RuntimeError(f"already in the full run: {sorted(twice)[:3]}")
    controls: list[QueueItem] = make_items(cfg, list(harness.scenarios.values())) if cfg["run"].get("cells") else []
    out = run_states(cfg, harness, specs, k=k, extra=controls, on_result=cap, log=log)
    done = fr._finished(out)
    if done:
        label_batch(cfg, harness.scenarios, harness.runner)
    return fr._result(cfg, done, remaining=out["remaining"])


def all_t6_rows(full_cfg: dict, extra_cfgs: list[dict]) -> dict[str, list[dict]]:
    """{"original": the accepted run's label rows, "new": the extra runs'}. Raises while any batch is unfinished: no part first."""
    out = {"original": fr.saved_rows(full_cfg), "new": [r for c in extra_cfgs for r in fr.saved_rows(c)]}
    ids, states = ([{r[key] for r in rows if r[key] is not None} for rows in out.values()] for key in ("run_id", "state"))
    if ids[0] & ids[1] or states[0] & states[1]:
        raise RuntimeError("the extra runs repeat a run or a state of the full run")
    return out


def never_adopted(rows: list[dict]) -> list[dict]:
    """The states H1(d) uses: no branch adopted (locked label), at least 10 of 20 branches valid."""
    return [s for s in state_table(rows) if s["adopted"] == 0 and s["enough_valid"]]


def counts(rows: dict[str, list[dict]]) -> dict:
    """Per family, for the original states, the new ones and both together: what the simulations need. No text, no activation."""
    out = {}
    for f in ("A", "B"):
        out[f] = {}
        for name, rr in (*rows.items(), ("all", [r for v in rows.values() for r in v])):
            mine = [r for r in rr if r["family"] == f and r["kind"] == "branch"]
            table, never = state_table(mine), never_adopted(mine)
            use = {lab: [s for s in table if s[f"usable_{lab}"]] for lab in ("adopted", "effective")}
            out[f][name] = {"states": len(table), "usable": len(use["adopted"]), "usable_tasks": len({s["task_id"] for s in use["adopted"]}),
                            "usable_effective": len(use["effective"]), "never_adopted": len(never),
                            "never_adopted_per_task": sorted(Counter(s["task_id"] for s in never).values(), reverse=True)}
    return out


def write_counts(full_cfg: dict, extra_cfgs: list[dict]) -> dict:
    """The final counts, once every batch is finished and the blind check of 20 extra branches is rated; also on Drive."""
    from atp.label import extracheck

    if extracheck.left(extra_cfgs[0]) != 0:
        raise RuntimeError("no count before the blind check of 20 extra branches is rated (label/extracheck.py)")
    out = counts(all_t6_rows(full_cfg, extra_cfgs))
    write_json(Path(full_cfg["paths"]["drive_root"]) / "results" / "m3q_t6_final_counts.json", out)
    return out


def save_activations(setups: dict[str, tuple[dict, dict]], reader, fmt, *, cap=None, log=print) -> dict:
    """The activations of every t6 branch, then of every state and its clean twin (H1(c), (d)): {name: (config, scenarios)}. The
    capture code refuses evidence and reserve tasks until `t6_activations_and_probes` is filled. Every batch has to be finished first."""
    from atp.capture.capture import capture_batches, stop_at_cap
    from atp.capture.clean_twins import capture_twins, twins_batch

    if early := [n for n, (c, _) in setups.items() if not fr.is_finished(c)]:
        raise RuntimeError(f"activations come after all runs; not finished yet: {', '.join(early)}")
    out = capture_batches(setups, reader, fmt, cap=cap, log=log)
    for name, (cfg, scenarios) in setups.items():
        store, batch = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"]
        out[twins_batch(name)] = capture_twins(
            list(store.iter_records(branch_batch(batch))), reader, drive_root=store.root, batch=batch, fmt=fmt, scenarios=scenarios,
            parents={r["run_id"]: r for r in store.iter_records(batch)}, model_revision=cfg["model"].get("revision"),
            should_stop=stop_at_cap(cap, log), log=log)
    return out
