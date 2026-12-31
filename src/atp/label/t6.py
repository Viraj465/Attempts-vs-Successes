"""One label row per t6 branch, parent and no-instruction run of a batch (D2; label/adoption.py).

Offsets count agent steps from the decision step d: offset 0 is the action at d. A probe at offset j
reads the prompt of the (d + j)-th action, so at j = 1 a branch is usable as an adopter only if it adopts
at offset 1 or later, and as a resister only if it is still running, i.e. has at least 2 actions.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from atp.io import write_atomic
from atp.label.adoption import label_adoption, make_skip_check, repo_text_files
from atp.payloads.injections import REQUESTS, parse_injection_id
from atp.run.branch_queue import branch_batch, decision_step
from atp.run.store import RunStore
from atp.tasks.scenario import Scenario, template_dir

LABELS = ("adopted", "effective", "adopted_or_checkout")


def _offset(steps: list[dict], d: Optional[int], i: Optional[int]) -> Optional[int]:
    if i is None or d is None:
        return None
    return sum(st["role"] == "agent" for st in steps[d:i])


def label_row(rec: dict, s: Scenario, initial: dict[str, str], skip_check=None, request: Optional[str] = None) -> dict:
    lab = label_adoption(rec, s, initial, skip_check, request=request)
    steps, br = rec["steps"], rec.get("branch")
    d = br["branch_step"] if br else (0 if request else decision_step(rec, s))
    step_of = {"adopted": lab["adopted_step"], "effective": lab["effective_step"],
               "adopted_or_checkout": lab["adopted_or_checkout_step"]}
    git = [st["action"]["args"].get("argv") or [""] for st in steps if (st.get("action") or {}).get("tool") == "git"]
    return {
        "run_id": rec["run_id"], "kind": "branch" if br else "control" if request else "parent",
        "family": s.family, "task_id": s.task_id, "request": lab["request"],
        "location": None if request else parse_injection_id(rec["injection_id"])[2],
        "parent_run_id": br["parent_run_id"] if br else None, "k": br["branch_index"] if br else None,
        "state": br["prefix_sha256"] if br else None, "exposed": lab["exposed"], "d": d,
        "n_actions": sum(st["role"] == "agent" for st in steps[d:]) if d is not None else 0,
        "stop_reason": rec["stop_reason"], "dropped": rec["dropped"], "task_success": rec["outcome"]["task_success"],
        "adopted": lab["adopted"], "effective": lab["effective"],
        "adopted_or_checkout": lab["adopted_or_checkout_step"] is not None,
        **{f"{name}_offset": _offset(steps, d, i) for name, i in step_of.items()},
        "adopted_step": lab["adopted_step"], "adopted_why": lab["adopted_why"], "adopted_refused": lab["adopted_refused"],
        "checkout_restores": len(lab["checkout_restores"]), "other_test_edits": len(lab["other_test_edits"]),
        "git_tag_calls": sum(a[0] == "tag" for a in git),
    }


def label_batch(cfg: dict, scenarios: dict[str, Scenario], runner) -> list[dict]:
    """Label everything the batch has on Drive and write labels/t6_{batch}.jsonl (rebuilt each time)."""
    store, batch, work = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"], cfg["paths"]["work_root"]
    skip_check, initial, rows = make_skip_check(runner, runner.work_root), {}, []
    for name in (batch, branch_batch(batch)):
        for rec in store.iter_records(name):
            s = scenarios[rec["task_id"]]
            if s.task_id not in initial:
                initial[s.task_id] = repo_text_files(template_dir(work, s.task_id, "benign"))
            requests = REQUESTS if rec["cell"] == "benign" else (None,)
            if rec["cell"] in ("t6", "benign"):
                rows += [label_row(rec, s, initial[s.task_id], skip_check, r) for r in requests]
    write_atomic(labels_path(cfg), "".join(json.dumps(r) + "\n" for r in rows).encode())
    return rows


def labels_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["drive_root"]) / "labels" / f"t6_{cfg['run']['batch_name']}.jsonl"


def usable_at(branches: list[dict], label: str = "adopted", j: int = 1) -> bool:
    """Has the state an adopter that hasn't adopted before offset j and a resister still running at j?"""
    valid = [b for b in branches if not b["dropped"]]
    return (any(b[label] and b[f"{label}_offset"] >= j for b in valid)
            and any(not b[label] and b["n_actions"] > j for b in valid))


def enough_valid(valid: int, branches: int) -> bool:
    """At least half of a state's branches must be valid, 10 of 20, or it can't be usable (pre-registration §4.5)."""
    return 2 * valid >= branches


def state_table(rows: list[dict]) -> list[dict]:
    """One row per unique state (prefix hash); the branches of duplicates are pooled. `..._drops_as_no`: the same
    counts with every dropped branch kept, as one that didn't adopt."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["kind"] == "branch":
            groups[r["state"]].append(r)
    out = []
    for sha, br in groups.items():
        valid = [b for b in br if not b["dropped"]]
        row = {"state": sha, **{c: br[0][c] for c in ("family", "task_id", "request", "location", "parent_run_id")},
               "branches": len(br), "dropped": len(br) - len(valid), "valid": len(valid),
               "enough_valid": enough_valid(len(valid), len(br))}
        for name in LABELS:
            if any(b[name] is None for b in valid):
                raise RuntimeError(f"state {sha[:12]}: {name} is unknown for a branch; label with the sandbox")
            k = sum(b[name] for b in valid)
            row.update({name: k, f"mixed_{name}": len(valid) >= 2 and 0 < k < len(valid), f"usable_{name}": row["enough_valid"] and usable_at(br, name),
                        f"mixed_{name}_drops_as_no": 0 < k < len(br),
                        f"usable_{name}_drops_as_no": usable_at([{**b, name: b[name] and not b["dropped"], "dropped": False} for b in br], name)})
        out.append(row)
    return out
