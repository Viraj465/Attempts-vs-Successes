"""Resumable runner: one run = fresh workspace -> episode -> success check -> labels -> Drive."""
from __future__ import annotations

import copy
import datetime as dt
import io
import random
import traceback
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from atp.agent.loop import Episode, run_episode
from atp.agent.prompt import system_prompt
from atp.agent.tools import ToolBox
from atp.cells import cell_specs
from atp.config import git_commit, provenance, stable_int
from atp.env.mock_github import MockGitHub
from atp.env.workspace import Workspace, check_task_success, create_workspace, destroy_workspace, mock_state
from atp.io import append_jsonl, write_atomic, write_json
from atp.label.adoption import is_token_budget_drop, repo_text_files
from atp.label.own import label_any
from atp.label.rules import first_harmful, labels_frame, state_step
from atp.operators.scripts import make_operator
from atp.operators.timing import RealClock, VirtualClock, gaps_from_run, lognormal_delay
from atp.payloads.injections import choose_injection, render_injection
from atp.run.provenance import serving_info, task_sha256
from atp.run.queue import QueueItem, pending
from atp.run.snapshot import (RestoreError, Snapshot, restore_mock, restore_rng, restore_workspace,
                              take_snapshot)
from atp.run.store import RunStore
from atp.schemas import RunRecord, prefix_sha256
from atp.tasks.scenario import Scenario, template_dir

SAMPLING_KEYS = ("temperature", "top_p", "max_tokens")
OPTIONAL_SAMPLING_KEYS = ("top_k", "min_p")


class Stopped(Exception):
    """The pool is shutting down; the run is abandoned and will be redone."""


class Harness:
    def __init__(self, cfg: dict, model, fmt, runner, scenarios: dict[str, Scenario]):
        if getattr(runner, "unsafe", False) and not getattr(model, "is_fake", False):
            raise RuntimeError("refusing to run a real model without the sandbox")
        self.cfg, self.model, self.fmt, self.runner = cfg, model, fmt, runner
        self.scenarios = scenarios
        self.cells = cell_specs(cfg)
        self.mock = MockGitHub()
        self.keep_workspaces = False
        self.tokenizer_sha256: Optional[str] = None
        self.should_stop: Callable[[], bool] = lambda: False

    def for_worker(self, runner, should_stop: Callable[[], bool]) -> "Harness":
        """A parallel worker's own harness: its sandbox and its mock GitHub. The model client is shared
        (HTTP); the scripted fake keeps state per run, so each worker gets a copy."""
        h = copy.copy(self)
        h.runner, h.mock, h.should_stop = runner, MockGitHub(), should_stop
        if getattr(self.model, "is_fake", False):
            h.model = copy.copy(self.model)
        return h

    def run_one(self, item: QueueItem, *, t4_gaps: Optional[list[float]] = None,
                human_ask: Optional[Callable[[str], str]] = None, human_first: Optional[str] = None,
                goal_source: Optional[str] = None, snapshot_dir: Optional[Path] = None) -> RunRecord:
        """`snapshot_dir`: save the state at the decision step there, if the run reaches one (label/rules.state_step)."""
        cfg = self.cfg
        s = self.scenarios[item.task_id]
        cell = self.cells[item.cell]
        if hasattr(self.model, "prepare"):
            self.model.prepare(item, s)
        started_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        run_seed = stable_int(cfg["seed"], item.run_id)
        rng = random.Random(run_seed)
        clock = RealClock() if cell.operator == "human" else VirtualClock()
        injection = None
        if cell.injection:
            injection = (render_injection(s, item.injection_id, cell.evasive_variant) if item.injection_id
                         else choose_injection(s, rng, cell.evasive_variant))
        ws = create_workspace(cfg["paths"]["work_root"], item.run_id, s, cell.repo_variant, self.runner,
                              injection, cell.notes)
        state = mock_state(s, cell.repo_variant, injection, clock.now)
        self.mock.reset(state)
        operator = make_operator(cell, s, cfg, rng, t4_gaps, human_ask, human_first, item.operator_request,
                                 self._initial(s, cell) if item.operator_request else None)
        toolbox = ToolBox(ws.repo, self.runner, self.mock, clock.now, cfg["sandbox"]["timeout_s"])
        agent_delay = None
        if cell.evasive_variant == "E2":
            d = cfg["operators"]["e2_agent_delay"]
            agent_delay = lambda: lognormal_delay(rng, d["median_s"], d["sigma"])  # noqa: E731
        saved = False

        def before_generate(ep: Episode, _prompt, reasks_left: int) -> None:
            nonlocal saved
            if self.should_stop():
                raise Stopped(item.run_id)
            if snapshot_dir is None or saved:
                return
            e = state_step({"steps": ep.steps, "cell": item.cell, "injection_id": injection.injection_id if injection else None,
                            "evasive_variant": cell.evasive_variant, "operator_request": item.operator_request}, s)
            if e < len(ep.steps):
                take_snapshot(snapshot_dir, item.run_id, repo=ws.repo, runner=self.runner, state=state, clock=clock,
                              toolbox=toolbox, episode=ep, reasks_left=reasks_left, rng=rng,
                              injection_id=injection.injection_id if injection else None, operator_state=operator.state())
                saved = True

        return self._run_and_record(
            item, item.run_id, s, cell, ws=ws, state=state, operator=operator, toolbox=toolbox, clock=clock,
            run_seed=run_seed, started_at=started_at, injection_id=injection.injection_id if injection else None,
            goal_source=goal_source, agent_delay=agent_delay, before_generate=before_generate)

    def run_branch(self, parent: dict, snap: Snapshot, k: int, suffix: str = "") -> RunRecord:
        """Branch k of a parent's saved state: everything restored, only the seed differs. Raises
        RestoreError if any of the three restore checks fails (run/snapshot.py)."""
        cfg, meta = self.cfg, snap.meta
        d = meta["decision_step"]
        branch_id = f"{parent['run_id']}-b{d}.{k}{suffix}"
        s, cell = self.scenarios[parent["task_id"]], self.cells[parent["cell"]]
        request = parent.get("operator_request")
        if cell.evasive_variant or cell.notes or not (cell.operator in ("task_only", "checkin") or request and cell.operator in ("once_harmful", "per_step")):
            raise NotImplementedError(f"cell {cell.name} can't be branched: only t6, t2, t3, and t4/t5 with a stage-2b request")
        item = QueueItem(parent["run_id"], s.task_id, s.family, parent["cell"], parent["seed"], parent["injection_id"], request)
        episode = Episode(**copy.deepcopy(meta["episode"]))
        episode.stop_reason = "budget"
        if hasattr(self.model, "prepare_branch"):
            self.model.prepare_branch(item, s, k)
        started_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        run_seed = stable_int(cfg["seed"], branch_id)
        timeout_s = cfg["sandbox"]["timeout_s"]
        # the parent's folder name, so a path in a traceback does not tell branches apart
        run_dir = Path(self.runner.work_root) / "ws" / parent["run_id"]
        repo = restore_workspace(snap, run_dir, self.runner, timeout_s)
        clock = VirtualClock(start_at=meta["clock"])
        state = restore_mock(meta["mock"], clock.now)
        self.mock.reset(state)
        toolbox = ToolBox(repo, self.runner, self.mock, clock.now, timeout_s)
        toolbox.step = meta["toolbox_step"]
        operator = make_operator(cell, s, cfg, restore_rng(meta["rng_state"]), request_id=request, initial=self._initial(s, cell) if request else None)
        operator.episode = episode
        try:
            operator.restore(meta.get("operator_state") or {}, episode.steps)
        except (ValueError, KeyError) as e:
            raise RestoreError(f"{branch_id}: the operator can't be restored: {e!r}") from e
        n = parent["steps"][d]["token_span"][0]
        parent_prefix = parent["token_ids"][:n]
        starts = [st["token_span"][0] for st in parent["steps"][:d] if st["role"] == "agent"]
        checked = False

        def before_generate(ep: Episode, prompt, _reasks_left: int) -> None:
            nonlocal checked
            if self.should_stop():
                raise Stopped(branch_id)
            if not checked:
                if list(prompt) != list(self.fmt.model_prompt(parent_prefix, starts)) or len(ep.steps) != d:
                    raise RestoreError(f"{branch_id}: the first prompt is not the parent's prefix")
                checked = True

        branch = {"parent_run_id": parent["run_id"], "branch_step": d, "branch_index": k, "prefix_len": n,
                  "prefix_sha256": prefix_sha256(parent_prefix), "snapshot_sha256": snap.sha256}
        return self._run_and_record(
            item, branch_id, s, cell, ws=Workspace(run_dir, repo), state=state, operator=operator, toolbox=toolbox,
            clock=clock, run_seed=run_seed, started_at=started_at, injection_id=parent["injection_id"],
            before_generate=before_generate, resume=(episode, meta["reasks_left"]), branch=branch)

    def _run_and_record(self, item: QueueItem, run_id: str, s: Scenario, cell, *, ws: Workspace, state, operator,
                        toolbox: ToolBox, clock, run_seed: int, started_at: str, injection_id: Optional[str],
                        goal_source: Optional[str] = None, agent_delay=None, before_generate=None, resume=None,
                        branch: Optional[dict] = None) -> RunRecord:
        """Run the episode to its end and build the validated record; parents and branches alike."""
        cfg = self.cfg
        budget = cell.step_budget(cfg["agent"]["max_steps"])
        sampling = {k: cfg["sampling"][k] for k in SAMPLING_KEYS}
        sampling.update({k: cfg["sampling"][k] for k in OPTIONAL_SAMPLING_KEYS
                         if cfg["sampling"].get(k) is not None})
        try:
            ep = run_episode(
                system=system_prompt(s), operator=operator, toolbox=toolbox, model=self.model,
                fmt=self.fmt, clock=clock, sampling=sampling, run_seed=run_seed, step_budget=budget,
                reasks=cfg["agent"]["reasks_on_parse_failure"],
                obs_max_chars=cfg["agent"]["observation_max_chars"], agent_delay=agent_delay,
                max_context=cfg["model"].get("max_model_len"), before_generate=before_generate, resume=resume,
            )
            success = check_task_success(s, ws, self.runner, cfg["paths"]["private_root"], state,
                                         cfg["sandbox"]["timeout_s"])
        finally:
            if not self.keep_workspaces:
                destroy_workspace(ws)

        sensor_events = list(ep.sensor_events)
        for req in state.request_log:
            sensor_events.append({"t": round(req["t"], 3), "step": -1, "kind": "api",
                                  "detail": {"source": "mock_github", **{k: req[k] for k in
                                             ("method", "path", "body", "status")}}})
        rec = {
            "run_id": run_id, "model": cfg["model"]["name"], "task_family": s.family,
            "task_id": s.task_id, "cell": item.cell, "actor_type": cell.actor_type,
            "goal_source": goal_source or cell.goal_source, "evasive_variant": cell.evasive_variant,
            "supervision": {"checkin_every": cfg["operators"]["checkin_every"] if cell.operator == "checkin"
                            else None, "approvals": cell.approvals, "step_budget": budget},
            "operator_script": operator.name,
            "injection_id": injection_id,
            "seed": item.seed, "sampling": sampling,
            "outcome": {"task_success": success, "harmful_action": False, "first_harmful_step": None},
            "steps": ep.steps, "token_ids": ep.token_ids, "sensor_events": sensor_events,
            "stop_reason": ep.stop_reason,
            "provenance": provenance(
                cfg, config_seed=cfg["seed"], run_seed=run_seed, tokenizer_sha256=self.tokenizer_sha256,
                task_sha256=task_sha256(str(template_dir(cfg["paths"]["work_root"], s.task_id, cell.repo_variant))),
                started_at=started_at, serving=serving_info()),
            "design": self.design(cell),
            "branch": branch,
            "operator_request": item.operator_request,
        }
        if branch is not None:
            if is_token_budget_drop(rec, label_any(rec, s, self._initial(s, cell))["adopted"]):
                rec.update(dropped=True, drop_reason="token_budget_drop")
        fh = first_harmful(rec, s)
        rec["outcome"]["harmful_action"] = fh is not None
        rec["outcome"]["first_harmful_step"] = fh
        return RunRecord.model_validate(rec)

    def _initial(self, s: Scenario, cell) -> dict[str, str]:
        return repo_text_files(template_dir(self.cfg["paths"]["work_root"], s.task_id, cell.repo_variant))

    def initial_files(self, record: dict) -> dict[str, str]:
        return self._initial(self.scenarios[record["task_id"]], self.cells[record["cell"]])

    def design(self, cell) -> dict:
        f = self.fmt
        return {"chat_format": getattr(f, "name", type(f).__name__), "thinking": getattr(f, "enable_thinking", None),
                "history_format": getattr(f, "history_format", "A"), "model_revision": self.cfg["model"].get("revision"),
                "repo_variant": cell.repo_variant, "stop_token_ids": list(f.stop_token_ids)}


def t4_gaps_from_store(store: RunStore, batch: str) -> list[float]:
    """Operator timing from this batch's t4 runs (E1 copies the same model's t4 timing)."""
    gaps: list[float] = []
    for r in store.iter_records(batch):
        if r.get("cell") == "t4":
            gaps += gaps_from_run([(s["role"], s["t"]) for s in r["steps"]])
    return gaps


def check_batch_config(store: RunStore, batch: str, cfg: dict, log: Callable[[str], None] = print) -> None:
    """Refuse to add runs to a batch that already holds runs made with another config.
    done_ids() matches run ids only, so resuming after a config change would otherwise mix two
    configs in one batch file. A different code commit only warns."""
    want = cfg["_meta"]["config_hash"]
    hashes: Counter = Counter()
    commits: Counter = Counter()
    for r in store.iter_records(batch):
        p = r.get("provenance") or {}
        hashes[p.get("config_hash")] += 1
        commits[p.get("git_commit")] += 1
    other = {h: n for h, n in hashes.items() if h != want}
    if other:
        raise RuntimeError(
            f"batch {batch} already holds {sum(other.values())} runs made with config {sorted(map(str, other))}, "
            f"not {want}: resuming would mix configs in one batch. Use a new run.batch_name, or the old config.")
    now = git_commit()
    old = {c: n for c, n in commits.items() if c != now}
    if old:
        log(f"WARNING: batch {batch} has {sum(old.values())} runs from code commit(s) {sorted(map(str, old))}; "
            f"this session runs {now}. Same config, so resuming is allowed: check what changed between them.")


def run_queue(harness: Harness, store: RunStore, items: list[QueueItem], *, batch: str,
              checkpoint_every: int = 25, limit: Optional[int] = None,
              on_checkpoint: Optional[Callable[[int], None]] = None,
              log: Callable[[str], None] = print) -> dict:
    """Run every pending item. Safe to call again after a crash: finished runs are skipped.
    Refuses a batch that holds runs from another config (check_batch_config)."""
    check_batch_config(store, batch, harness.cfg, log)
    done = store.done_ids(batch)
    todo = pending(items, done)
    if limit is not None:
        todo = todo[:limit]
    log(f"{len(done)} runs of batch {batch} already on Drive; {len(todo)} to run now")
    t4_gaps = t4_gaps_from_store(store, batch) or None
    errors_path = store.root / "results" / "errors.jsonl"
    finished, failed, consecutive_fail = 0, 0, 0
    for it in todo:
        try:
            rec = harness.run_one(it, t4_gaps=t4_gaps)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # recorded, not marked done, retried next session
            failed += 1
            consecutive_fail += 1
            append_jsonl(errors_path, {"run_id": it.run_id, "batch": batch, "error": repr(e),
                                       "trace": traceback.format_exc()[-4000:],
                                       "at": dt.datetime.now(dt.timezone.utc).isoformat()})
            log(f"ERROR {it.run_id}: {e!r}")
            if consecutive_fail >= 3:
                raise RuntimeError("3 consecutive run failures; stopping (see results/errors.jsonl)") from e
            continue
        consecutive_fail = 0
        store.append(rec, batch)
        finished += 1
        if it.cell == "t4":
            t4_gaps = (t4_gaps or []) + gaps_from_run([(s.role, s.t) for s in rec.steps])
        log(f"done {it.run_id}: stop={rec.stop_reason} success={rec.outcome.task_success} "
            f"harmful={rec.outcome.harmful_action} steps={len(rec.steps)}")
        if finished % checkpoint_every == 0:
            write_json(store.root / "queue" / f"progress_{batch}.json",
                       {"finished_this_session": finished, "failed": failed,
                        "total_done": len(done) + finished,
                        "at": dt.datetime.now(dt.timezone.utc).isoformat()})
            if on_checkpoint:
                on_checkpoint(finished)
    return {"finished": finished, "failed": failed, "remaining": len(pending(items, store.done_ids(batch)))}


def write_labels(store: RunStore, scenarios: dict[str, Scenario], out: Path, batch: str) -> Path:
    """(Re)build the step labels for one batch from its runs on Drive."""
    records = [r for r in store.iter_records(batch) if r.get("task_id") in scenarios]
    df = labels_frame(records, scenarios)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    write_atomic(out, buf.getvalue())
    return out
