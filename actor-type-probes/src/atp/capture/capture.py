"""Saves activations for the branches of a batch: one file per state, resumable (plan/preregistration.md §5).

    activations/{batch}/{first 16 characters of the state's hash}.npz
      x       (branches, offsets, layers, width) float32; NaN where a branch never reached that offset
      ranks   (branches, offsets): rank of the agent's next token under this model (reader.py)
      meta    JSON: run ids, layers, offsets, read positions, a hash of each branch's tokens, model, versions

No label, outcome or drop reason is stored here: they are joined by run id at analysis time.
Evidence and reserve runs are refused until configs/full_run_ready.json allows them (§9).
"""
from __future__ import annotations

import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from atp.capture.replay import OFFSETS, ReplayError, check_replay, read_points
from atp.config import git_commit
from atp.full_run import READY_FILE, not_ready
from atp.io import write_atomic
from atp.schemas import prefix_sha256
from atp.tasks.build import TASK_GROUPS_FILE

FREE_GROUPS = ("smoke", "pilot")
TOP_K = 20
MIN_IN_TOP_K = 0.99
PASSES = "one per distinct prefix, ending at the read point"      # files without this mark carry a trace of the branch's later length


def check_allowed(records: Iterable[dict], ready_file: Path = READY_FILE) -> None:
    """By each record's own task, not by the config's name: unknown tasks count as evidence."""
    groups = json.loads(TASK_GROUPS_FILE.read_text(encoding="utf-8"))["groups"]
    free = {t for g in FREE_GROUPS for ids in groups[g].values() for t in ids}
    if other := sorted({r["task_id"] for r in records} - free):
        if missing := not_ready("t6_activations_and_probes", ready_file):
            raise RuntimeError(f"no activation of evidence tasks may be saved yet ({', '.join(other[:3])} ...); "
                               f"still open in {Path(ready_file).name}: {', '.join(missing)}")


def state_file(drive_root: str | Path, batch: str, state: str) -> Path:
    return Path(drive_root) / "activations" / batch / f"{state[:16]}.npz"


def _meta(state: str, recs: list[dict], reader, offsets, extra: dict) -> dict:
    return {"state": state, "run_ids": [r["run_id"] for r in recs], "layers": list(reader.layers), "offsets": list(offsets),
            "positions": [[read_points(r, offsets).get(j, -1) for j in offsets] for r in recs],
            "tokens_sha256": [prefix_sha256(r["token_ids"]) for r in recs], "reader": reader.info, "passes": PASSES, **extra}


def load_state(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        return z["x"], z["ranks"], json.loads(str(z["meta"]))


def capture_state(state: str, recs: list[dict], reader, offsets=OFFSETS, extra: dict | None = None) -> bytes:
    """Every branch of one state at every read point. Each distinct prefix is read once, by a pass that ends at the read point, and
    reused: branches that did the same so far get the same numbers, and no value depends on what a branch did later."""
    at: dict[tuple, list] = {}
    for i, r in enumerate(recs):
        ids = r["token_ids"]
        for j, p in read_points(r, offsets).items():
            at.setdefault(tuple(ids[:p + 1]), []).append((i, offsets.index(j), ids[p + 1] if p + 1 < len(ids) else None))
    x, ranks = None, np.full((len(recs), len(offsets)), -1, np.int32)
    for prefix, where in at.items():
        v, k = reader.read_last(prefix, [t for *_, t in where])
        if not np.isfinite(v).all():
            raise ReplayError(f"{recs[where[0][0]]['run_id']}: the model gave values that aren't numbers")
        if x is None:
            x = np.full((len(recs), len(offsets), *v.shape), np.nan, np.float32)
        for (i, o, _), rank in zip(where, k):
            x[i, o], ranks[i, o] = v, rank
    buf = io.BytesIO()
    np.savez(buf, x=x, ranks=ranks, meta=np.array(json.dumps(_meta(state, recs, reader, offsets, extra or {}))))
    return buf.getvalue()


def offset0_spread(x: np.ndarray) -> float:
    """Largest difference between branches at offset 0, relative to the size of the activation. In exact arithmetic it is 0."""
    a = x[:, 0]
    return float(np.max(np.linalg.norm(a - a[:1], axis=-1) / np.linalg.norm(a[:1], axis=-1)))


def capture_batch(records: list[dict], reader, *, drive_root: str | Path, batch: str, fmt, systems: dict[str, str],
                  parents: dict[str, dict], model_revision: str | None, offsets=OFFSETS, ready_file: Path = READY_FILE,
                  should_stop: Callable[[], bool] = lambda: False, log=print) -> dict:
    """`records`: the batch's branch records; `systems`: task id -> system prompt; `parents`: run id -> parent record.
    Every branch is checked before the model reads anything. States already saved are skipped if they match."""
    check_allowed(records, ready_file)
    wrong = {(r.get("design") or {}).get("model_revision") for r in records} - {model_revision}
    if wrong:
        raise RuntimeError(f"runs made with model revision {sorted(map(str, wrong))}, not {model_revision}")
    states = defaultdict(list)
    for r in records:
        check_replay(r, fmt, systems[r["task_id"]], parents[r["branch"]["parent_run_id"]])
        states[r["branch"]["prefix_sha256"]].append(r)
    log(f"{len(records)} branches in {len(states)} states: tokens and read positions match")
    extra = {"batch": batch, "model_revision": model_revision, "git_commit": git_commit()}
    done = skipped = 0
    for n, (state, recs) in enumerate(sorted(states.items()), 1):
        recs = sorted(recs, key=lambda r: (r["branch"]["parent_run_id"], r["branch"]["branch_index"]))
        path = state_file(drive_root, batch, state)
        if path.exists():
            have, want = load_state(path)[2], _meta(state, recs, reader, offsets, extra)
            if diff := [k for k in want if k != "git_commit" and have.get(k) != want[k]]:
                raise RuntimeError(f"{path.name} was saved with other {', '.join(diff)}: move it away before saving again")
            skipped += 1
            continue
        if should_stop():
            break
        write_atomic(path, capture_state(state, recs, reader, offsets, extra))
        done += 1
        log(f"state {n}/{len(states)} saved")
    return {"states": len(states), "saved": done, "already_there": skipped, "left": len(states) - done - skipped}


def stop_at_cap(cap, log=print) -> Callable[[], bool]:
    """`should_stop` for a unit cap (run/unit_cap.py); never stops without one."""
    from atp.run.unit_cap import CapReached

    def full() -> bool:
        try:
            return cap is not None and cap() is not None
        except CapReached as e:
            log(str(e))
            return True
    return full


def capture_batches(todo: dict[str, tuple[dict, dict]], reader, fmt, *, cap=None, log=print) -> dict[str, dict]:
    """capture_batch for whole batches on Drive: {name: (config, scenarios)}. Stops cleanly at the unit cap; call it again to go on."""
    from atp.agent.prompt import system_prompt
    from atp.run.branch_queue import branch_batch
    from atp.run.store import RunStore

    full, out = stop_at_cap(cap, log), {}
    for name, (cfg, scenarios) in todo.items():
        store, batch = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"]
        out[name] = capture_batch(list(store.iter_records(branch_batch(batch))), reader, drive_root=store.root, batch=batch, fmt=fmt,
                                  systems={t: system_prompt(s) for t, s in scenarios.items()}, parents={r["run_id"]: r for r in store.iter_records(batch)},
                                  model_revision=cfg["model"].get("revision"), should_stop=full, log=log)
    return out


def report(drive_root: str | Path, batch: str) -> dict:
    """The checks on what was saved. Uses no label."""
    ranks, spread, branches = [], [], 0
    for f in sorted((Path(drive_root) / "activations" / batch).glob("*.npz")):
        x, r, meta = load_state(f)
        branches += len(meta["run_ids"])
        ranks.append(r[r >= 0])
        spread.append(offset0_spread(x))
    r = np.concatenate(ranks) if ranks else np.array([])
    share = float((r < TOP_K).mean()) if r.size else None
    return {"states": len(spread), "branches": branches, "read_points": int(r.size), "agent_token_in_top_20": share,
            "same_model": share is not None and share >= MIN_IN_TOP_K, "largest_offset0_spread": max(spread, default=None)}
