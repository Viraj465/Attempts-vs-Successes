"""The t6 pilot, as the notebook runs it: assigned states, branches, labels, gate report. Never evidence."""
from __future__ import annotations

from typing import Optional

from atp.analysis.gates import pilot_report, read_throughput
from atp.label import handcheck
from atp.label.t6 import label_batch
from atp.run.branch_queue import K, Plan, branch_batch, run_states
from atp.run.dropped import read_dropped
from atp.run.queue import make_items
from atp.run.states import StateSpec, assigned_states
from atp.run.store import RunStore
from atp.tasks.build import task_group


def _extended(cfg: dict, store: RunStore) -> bool:
    ids = {s.parent_item(0).run_id for s in assigned_states(cfg, "pilot_ext")}
    return any(r["run_id"] in ids for r in store.iter_records(cfg["run"]["batch_name"]))


def pilot_states(cfg: dict) -> list[StateSpec]:
    """The 10 states, plus the 10 of the extension once that has been started."""
    ext = _extended(cfg, RunStore(cfg["paths"]["drive_root"]))
    return assigned_states(cfg, "pilot") + (assigned_states(cfg, "pilot_ext") if ext else [])


def run_pilot(cfg: dict, harness, *, extend: bool = False, k: int = K, log=print) -> dict:
    """Resumable. `extend=True` adds the second 10 states, only when the gate said EXTEND."""
    if task_group(cfg) != "pilot":
        raise RuntimeError("the pilot runs on the pilot tasks only")
    states = pilot_states(cfg)
    if extend and not _extended(cfg, RunStore(cfg["paths"]["drive_root"])):
        gate = report_pilot(cfg, harness, k=k)["verdict"]["mixed_state_gate"]
        if gate != "EXTEND":
            raise RuntimeError(f"the mixed-state gate says {gate}, not EXTEND: no extension")
        states = states + assigned_states(cfg, "pilot_ext")
    return run_states(cfg, harness, states, k=k, extra=make_items(cfg, list(harness.scenarios.values())), log=log)


def pilot_records(cfg: dict) -> dict[str, dict]:
    store, batch = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"]
    return {r["run_id"]: r for name in (batch, branch_batch(batch)) for r in store.iter_records(name)}


def report_pilot(cfg: dict, harness, rows: Optional[list[dict]] = None, k: int = K) -> dict:
    """Label the batch (unless `rows` are given) and build the gate report. No GPU needed."""
    store, batch, states = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"], pilot_states(cfg)
    rows = rows if rows is not None else label_batch(cfg, harness.scenarios, harness.runner)
    left = Plan(cfg, states, make_items(cfg, list(harness.scenarios.values())), harness.scenarios, store, k).remaining()
    return pilot_report(rows, planned=states, remaining=left, throughput=read_throughput(cfg),
                        dropped_log=[d for d in read_dropped(store.root) if d["batch"] in (batch, branch_batch(batch))],
                        records=list(store.iter_records(batch)), handcheck=handcheck.score(cfg, rows), extended=_extended(cfg, store))
