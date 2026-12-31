"""The branch queue: parents, their snapshots and K branches per state, on parallel workers (stage 2a).

Everything is decided from what is on Drive, so a crash or an interrupted cell loses only the runs in
flight: call run_states again and it continues. A run is done when its validated line is in the batch file.

  runs/{batch}.jsonl             parents and benign runs
  runs/{batch}_branches.jsonl    branches, ids {parent}-b{d}.{k}
  snapshots/{batch}/             one .tar + .json per parent that reached its decision step
  results/dropped_runs.csv       every dropped branch and every parent that gave no state
  results/throughput_{batch}.jsonl   one row per call

One writer: the calling thread writes every record and decides what to queue next. Workers only run
things. Each worker has its own sandbox user, folders, mock GitHub, clock and ToolBox.
"""
from __future__ import annotations

import datetime as dt
import itertools
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from atp.env.sandbox import make_runner
from atp.io import append_jsonl
from atp.label.rules import state_step
from atp.run.dropped import log_dropped, read_dropped
from atp.run.queue import QueueItem
from atp.run.runner import Harness, Stopped, check_batch_config
from atp.run.snapshot import RestoreError, Snapshot, load_snapshot, snapshot_exists
from atp.run.states import MAX_RETRIES, StateSpec
from atp.run.store import RunStore

K = 20
MAX_CONSECUTIVE_FAILURES = 3
_LIVE: list[threading.Thread] = []


def branch_batch(batch: str) -> str:
    return f"{batch}_branches"


def parents_batch(cfg: dict) -> str:
    """`run.parents_batch`: branch another batch's states again (the temperature check). Its parents and
    snapshots are only read; `run.branch_suffix` keeps the branch ids, and so the seeds, apart."""
    return cfg["run"].get("parents_batch") or cfg["run"]["batch_name"]


def snapshot_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["drive_root"]) / "snapshots" / parents_batch(cfg)


def branch_id(parent: dict, d: int, k: int, suffix: str = "") -> str:
    return f"{parent['run_id']}-b{d}.{k}{suffix}"


def decision_step(parent: dict, scenario) -> Optional[int]:
    """d = the agent step right after the state was reached (t6: the injection was read); None if there is none."""
    e = state_step(parent, scenario)
    after = [st["i"] for st in parent["steps"][e + 1:] if st["role"] == "agent"]
    return after[0] if after else None


def no_state_reason(parent: dict, scenario) -> Optional[str]:
    """Why this parent gives no state (a reason of results/dropped_runs.csv), or None if it gives one."""
    if decision_step(parent, scenario) is not None:
        return None
    if parent["stop_reason"] == "context_limit":
        return "context_limit_before_branch_point"
    if state_step(parent, scenario) < len(parent["steps"]):
        return "no_decision_step"
    return "not_exposed" if parent["cell"].startswith("t6") else "target_not_visible"


class Plan:
    """What is done and what comes next. Used by the writer thread only."""

    def __init__(self, cfg: dict, specs: list[StateSpec], extra: list[QueueItem], scenarios: dict, store: RunStore, k: int):
        self.cfg, self.specs, self.extra, self.scenarios, self.store, self.k = cfg, specs, extra, scenarios, store, k
        self.batch, self.snaps = cfg["run"]["batch_name"], snapshot_dir(cfg)
        self.parents_batch, self.suffix = parents_batch(cfg), cfg["run"].get("branch_suffix", "")
        self.parents = {r["run_id"]: r for r in store.iter_records(self.parents_batch)}
        self.done_branches = store.done_ids(branch_batch(self.batch))
        self.logged = {(r["batch"], r["run_id"], r["reason"]) for r in read_dropped(store.root)}
        self.queued: set[str] = set()
        self.owner: dict[str, str] = {}

    def drop(self, batch: str, run_id: str, stage: str, reason: str, detail: str = "") -> None:
        if (batch, run_id, reason) not in self.logged:
            log_dropped(self.store.root, batch=batch, run_id=run_id, stage=stage, reason=reason, detail=detail)
            self.logged.add((batch, run_id, reason))

    def advance(self, n: int, spec: StateSpec) -> tuple[Optional[dict], list[tuple]]:
        """The state's parent (None while it has none) and the tasks to queue for it now."""
        for attempt in range(MAX_RETRIES + 1):
            item = spec.parent_item(attempt)
            parent = self.parents.get(item.run_id)
            if parent is None:
                if self.parents_batch != self.batch:
                    raise RuntimeError(f"{item.run_id} is not in {self.parents_batch}: finish that batch first")
                return None, self._new([((0, n, attempt), "parent", item)])
            s = self.scenarios[spec.task_id]
            if (self.parents_batch, item.run_id, "duplicate_prefix") in self.logged:
                continue
            reason, detail = no_state_reason(parent, s), f"attempt {attempt} of {MAX_RETRIES}"
            if reason is None:
                d = decision_step(parent, s)
                sha = _prefix_hash(parent, d)
                if self.owner.setdefault(sha, item.run_id) == item.run_id:
                    if not snapshot_exists(self.snaps, item.run_id):
                        raise RestoreError(f"{item.run_id} reached its decision step but has no snapshot")
                    ids = [(k, branch_id(parent, d, k, self.suffix)) for k in range(self.k)]
                    return parent, self._new([((1, n, k), "branch", (parent, k, b)) for k, b in ids
                                              if b not in self.done_branches])
                reason, detail = "duplicate_prefix", f"same state as {self.owner[sha]}; {detail}"
            self.drop(self.parents_batch, item.run_id, "branching", reason, detail)
        return None, []

    def _new(self, tasks: list[tuple]) -> list[tuple]:
        out = []
        for t in tasks:
            name = t[2].run_id if t[1] != "branch" else t[2][2]
            if name not in self.queued:
                self.queued.add(name)
                out.append(t)
        return out

    def start(self) -> list[tuple]:
        tasks = [t for n, spec in enumerate(self.specs) for t in self.advance(n, spec)[1]]
        return tasks + self._new([((0, len(self.specs) + i, 0), "plain", it) for i, it in enumerate(self.extra)
                                  if it.run_id not in self.parents])

    def remaining(self) -> dict:
        self.queued.clear()
        tasks = self.start()
        return {kind: sum(t[1] == kind for t in tasks) for kind in ("parent", "branch", "plain")}


def _prefix_hash(parent: dict, d: int) -> str:
    from atp.schemas import prefix_sha256

    return prefix_sha256(parent["token_ids"][:parent["steps"][d]["token_span"][0]])


def _generated(rec: dict, first_step: int = 0) -> int:
    return sum(st["token_span"][1] - st["token_span"][0] for st in rec["steps"][first_step:] if st["role"] == "agent")


def run_states(cfg: dict, harness: Harness, specs: list[StateSpec], *, k: int = K, extra: Optional[list[QueueItem]] = None,
               workers: Optional[int] = None, snapshot_extra: bool = False, on_result: Optional[Callable[[str, dict], None]] = None,
               stop_timeout_s: float = 700.0, log: Callable[[str], None] = print) -> dict:
    """Run every missing parent, branch and extra (unbranched) run. Safe to call again.
    `snapshot_extra`: save the extras' states too, because they may be branched later (stage 2b: Gate B's runs)."""
    global _LIVE
    _LIVE = [t for t in _LIVE if t.is_alive()]
    if _LIVE:
        raise RuntimeError(f"{len(_LIVE)} workers of the interrupted call are still finishing a generation; try again in a minute")
    store, batch = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"]
    check_batch_config(store, batch, cfg, log)
    check_batch_config(store, branch_batch(batch), cfg, log)
    plan = Plan(cfg, specs, extra or [], harness.scenarios, store, k)
    first = plan.start()
    n_workers = max(1, min(workers or cfg["run"].get("workers", 4), len(first) * max(k, 1)))
    log(f"{batch}: {len(plan.parents)} parents and other runs, {len(plan.done_branches)} branches on Drive; "
        f"{len(first)} tasks to start with, {n_workers} workers")
    stats = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "workers": n_workers, "parent": 0,
             "branch": 0, "plain": 0, "failed": 0, "output_tokens": 0, "restore_failures": 0}
    if not first:
        return {**stats, "remaining": plan.remaining()}

    tasks: queue.PriorityQueue = queue.PriorityQueue()
    results: queue.Queue = queue.Queue()
    stop, order, inflight = threading.Event(), itertools.count(), 0
    cpu = threading.BoundedSemaphore(cfg["run"].get("cpu_slots") or os.cpu_count() or 1)
    cache, cache_lock = {}, threading.Lock()

    def snapshot(run_id: str) -> Snapshot:
        with cache_lock:
            if run_id not in cache:
                if len(cache) >= 32:
                    cache.pop(next(iter(cache)))
                cache[run_id] = load_snapshot(plan.snaps, run_id)
            return cache[run_id]

    def work(h: Harness) -> None:
        while True:
            _, _, task = tasks.get()
            if task is None:
                return
            _, kind, what = task
            try:
                if stop.is_set():
                    raise Stopped
                if kind == "branch":
                    rec = h.run_branch(what[0], snapshot(what[0]["run_id"]), what[1], suffix=plan.suffix)
                else:
                    rec = h.run_one(what, snapshot_dir=plan.snaps if kind == "parent" or snapshot_extra else None)
                results.put((task, rec, None))
            except BaseException as e:   # noqa: BLE001  (the writer decides; a worker never dies silently)
                results.put((task, None, (e, traceback.format_exc()[-4000:])))

    def put(new: list[tuple]) -> None:
        nonlocal inflight
        for t in new:
            tasks.put((t[0], next(order), t))
            inflight += 1

    fatal: Optional[BaseException] = None
    bad_in_a_row = 0

    def take(task, rec, err) -> None:
        """The single writer: store the result, then queue what it makes possible."""
        nonlocal fatal, bad_in_a_row
        prio, kind, what = task
        run_id = what[2] if kind == "branch" else what.run_id
        if err is not None:
            e, trace = err
            if isinstance(e, Stopped):
                return
            stats["failed"] += 1
            append_jsonl(store.root / "results" / "errors.jsonl",
                         {"run_id": run_id, "batch": branch_batch(batch) if kind == "branch" else batch, "error": repr(e),
                          "trace": trace, "at": dt.datetime.now(dt.timezone.utc).isoformat()})
            log(f"ERROR {run_id}: {e!r}")
            if isinstance(e, RestoreError):
                stats["restore_failures"] += 1
                plan.drop(branch_batch(batch), run_id, "branching", "restore_check_failed", str(e)[:300])
                fatal = fatal or e
            bad_in_a_row += 1
            if bad_in_a_row >= MAX_CONSECUTIVE_FAILURES and fatal is None:
                fatal = RuntimeError(f"{bad_in_a_row} failures in a row; stopping (see results/errors.jsonl). Last: {e!r}")
            return
        bad_in_a_row = 0
        store.append(rec, branch_batch(batch) if kind == "branch" else batch)
        rec = rec.model_dump(mode="json")
        stats[kind] += 1
        if kind == "branch":
            plan.done_branches.add(run_id)
            stats["output_tokens"] += _generated(rec, rec["branch"]["branch_step"])
            if rec["dropped"]:
                plan.drop(branch_batch(batch), run_id, "generation", rec["drop_reason"])
        else:
            plan.parents[run_id] = rec
            stats["output_tokens"] += _generated(rec)
            if kind == "parent" and not stop.is_set():
                put(plan.advance(prio[1], specs[prio[1]])[1])
        n = stats["parent"] + stats["branch"] + stats["plain"]
        if n % cfg["run"]["checkpoint_every"] == 0:
            log(f"{n} done this session ({stats['branch']} branches), {inflight} queued or running, {time.monotonic() - t0:.0f} s")
        if on_result is not None:
            on_result(kind, rec)

    # one after another: each may add a sandbox user
    pool = []
    for w in range(n_workers):
        runner = make_runner(cfg, fake_model=getattr(harness.model, "is_fake", False), worker=w)
        runner.cpu = cpu
        pool.append(threading.Thread(target=work, args=(harness.for_worker(runner, stop.is_set),), daemon=True, name=f"atp-w{w}"))
    t0 = time.monotonic()
    put(first)
    for t in pool:
        t.start()
    try:
        while inflight and fatal is None:
            try:
                got = results.get(timeout=0.5)
            except queue.Empty:
                continue
            inflight -= 1
            take(*got)
    finally:
        stop.set()
        for _ in pool:
            tasks.put(((-1, 0, 0), next(order), None))   # before anything still queued
        deadline = time.monotonic() + stop_timeout_s
        for t in pool:
            t.join(max(0.0, deadline - time.monotonic()))
        _LIVE = [t for t in pool if t.is_alive()]
        on_result = None
        while not results.empty():
            take(*results.get())
        stats["seconds"] = round(time.monotonic() - t0, 1)
        append_jsonl(store.root / "results" / f"throughput_{batch}.jsonl", stats)
    if fatal is not None:
        raise fatal
    out = {**stats, "remaining": plan.remaining()}
    log(f"{batch}: {out}")
    return out
