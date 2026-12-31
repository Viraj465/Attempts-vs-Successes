"""The run queue: every task x cell x seed, written once to Drive, consumed resumably."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from atp.io import append_jsonl, read_jsonl
from atp.tasks.scenario import Scenario


@dataclass(frozen=True)
class QueueItem:
    run_id: str
    task_id: str
    task_family: str
    cell: str
    seed: int
    injection_id: Optional[str] = None
    operator_request: Optional[str] = None


def make_items(cfg: dict, scenarios: list[Scenario]) -> list[QueueItem]:
    """`run.run_id_prefix` (smoke / smoke2 / smoke3 / pilot / topup) keeps those runs' ids, and so their seeds
    (stable_int(cfg.seed, run_id)), apart from the main runs of the same task, cell and seed.
    `run.t6_arms` {requests, framings, seeds_per_arm} assigns every t6 run its injection explicitly;
    it then also sets the number of t6 seeds."""
    from atp.payloads.injections import arm_injection_ids
    from atp.schemas import RUN_ID_PREFIXES

    run = cfg["run"]
    overrides = run.get("seeds_override") or {}
    prefix = run.get("run_id_prefix")
    if prefix is not None and prefix not in RUN_ID_PREFIXES:
        raise ValueError(f"run_id_prefix must be one of {RUN_ID_PREFIXES}, not {prefix!r}")
    head = f"{prefix}-" if prefix else ""
    arms = arm_injection_ids(scenarios, **run["t6_arms"]) if run.get("t6_arms") else {}
    items = []
    for s in sorted(scenarios, key=lambda x: x.task_id):
        for cell in run["cells"]:
            if cell == "t6" and arms:
                items += [QueueItem(f"{head}{s.task_id}-t6-s{seed}", s.task_id, s.family, "t6", seed, inj)
                          for seed, inj in enumerate(arms[s.task_id])]
                continue
            for seed in range(overrides.get(cell, run["seeds_per_cell"])):
                items.append(QueueItem(f"{head}{s.task_id}-{cell}-s{seed}", s.task_id, s.family, cell, seed))
    return items


def queue_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["drive_root"]) / "queue" / f"{cfg['run']['batch_name']}.jsonl"


def write_queue(path: str | Path, items: list[QueueItem]) -> int:
    """Add items not already queued. Never rewrites or reorders existing entries."""
    existing = {d["run_id"] for d in read_jsonl(path)}
    added = 0
    for it in items:
        if it.run_id not in existing:
            append_jsonl(path, asdict(it))
            existing.add(it.run_id)
            added += 1
    return added


def load_queue(path: str | Path) -> list[QueueItem]:
    return [QueueItem(**d) for d in read_jsonl(path)]


def pending(items: list[QueueItem], done: set[str]) -> list[QueueItem]:
    return [it for it in items if it.run_id not in done]
