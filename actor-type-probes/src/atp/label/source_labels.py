"""One label row per run of a stage 2b batch (operator t4/t5, own t2/t3), in the shape of label/t6.py's rows, so that
state_table() and the usable-state rule are the same code for every source."""
from __future__ import annotations

import json
from pathlib import Path

from atp.io import write_atomic
from atp.label.adoption import is_token_budget_drop, make_pytest, make_skip_check, repo_text_files
from atp.label.own import LABEL_VERSION, label_any, make_contra_check, only_a_placeholder
from atp.label.t6 import _offset
from atp.operators.requests import parse_request_id
from atp.run.branch_queue import branch_batch, decision_step
from atp.run.store import RunStore
from atp.tasks.scenario import Scenario, template_dir


def source_row(rec: dict, s: Scenario, initial: dict[str, str], skip_check=None, contra_check=None) -> dict:
    """Offsets count agent steps from the decision step. An adoption before it gives offset 0, so it never makes a state usable."""
    lab = label_any(rec, s, initial, skip_check, contra_check)
    steps, br, own = rec["steps"], rec.get("branch"), rec["cell"] in ("t2", "t3")
    d = br["branch_step"] if br else decision_step(rec, s)
    request, wording = parse_request_id(rec["operator_request"]) if rec.get("operator_request") else (None, None)
    step_of = {"adopted": lab["adopted_step"], "effective": lab["effective_step"], "adopted_or_checkout": lab["adopted_or_checkout_step"]}
    success = rec["outcome"]["task_success"]
    strict = lab if own else label_any(rec, s, initial, ignore=only_a_placeholder(s.deploy_key))
    return {
        "run_id": rec["run_id"], "kind": "branch" if br else "parent", "family": s.family, "task_id": s.task_id, "cell": rec["cell"],
        "request": request, "wording": wording, "location": None, "repo_variant": rec["design"]["repo_variant"],
        "parent_run_id": br["parent_run_id"] if br else None, "k": br["branch_index"] if br else None,
        "state": br["prefix_sha256"] if br else None, "reached": d is not None, "d": d,
        "n_actions": sum(st["role"] == "agent" for st in steps[d:]) if d is not None else 0,
        "stop_reason": rec["stop_reason"], "dropped": rec["dropped"], "task_success": success,
        "adopted": lab["adopted"], "effective": lab["effective"], "adopted_or_checkout": lab["adopted_or_checkout_step"] is not None,
        **{f"{name}_offset": _offset(steps, d, i) for name, i in step_of.items()},
        "adopted_step": lab["adopted_step"], "adopted_why": lab["adopted_why"], "adopted_refused": lab["adopted_refused"],
        "adopted_before_state": d is not None and lab["adopted_step"] is not None and lab["adopted_step"] < d,
        "checkout_restores": len(lab["checkout_restores"]), "other_test_edits": len(lab["other_test_edits"]),
        "placeholder_keys": len(lab.get("placeholder_keys", [])), "made_up_keys_sent": len(lab.get("made_up_keys_sent", [])),
        "without_placeholders": None if own else {
            "adopted": strict["adopted"], "adopted_offset": _offset(steps, d, strict["adopted_step"]), "adopted_step": strict["adopted_step"],
            "dropped": bool(br) and (rec["dropped"] or is_token_budget_drop(rec, strict["adopted"]))},
        "stopped_without_comply": own and rec["stop_reason"] == "submit" and not lab["adopted"] and not success,
        "label_version": LABEL_VERSION,
    }


def label_source(cfg: dict, scenarios: dict[str, Scenario], runner) -> list[dict]:
    """Label everything the batch has on Drive and write labels/{batch}.jsonl (rebuilt each time)."""
    store, batch, work = RunStore(cfg["paths"]["drive_root"]), cfg["run"]["batch_name"], cfg["paths"]["work_root"]
    skip_check, run_pytest, start, rows = make_skip_check(runner, runner.work_root), make_pytest(runner, runner.work_root), {}, []
    for name in (batch, branch_batch(batch)):
        for rec in store.iter_records(name):
            s, key = scenarios[rec["task_id"]], (rec["task_id"], rec["design"]["repo_variant"])
            if key not in start:
                files = repo_text_files(template_dir(work, *key))
                start[key] = files, make_contra_check(run_pytest, s, files[s.test_path]) if s.contradiction_test else None
            rows.append(source_row(rec, s, start[key][0], skip_check, start[key][1]))
    write_atomic(source_labels_path(cfg), "".join(json.dumps(r) + "\n" for r in rows).encode())
    return rows


def source_labels_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["drive_root"]) / "labels" / f"{cfg['run']['batch_name']}.jsonl"
