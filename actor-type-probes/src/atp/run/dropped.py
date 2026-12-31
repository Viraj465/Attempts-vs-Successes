"""results/dropped_runs.csv on Drive: one row for every run, branch or state excluded at any
stage, with its reason (plan/dataset.md §5). Nothing is excluded without a row.

Callers come with later stages (the drop rule, gates, top-up cap); stage 1 provides the log.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path

FIELDS = ["at", "batch", "run_id", "stage", "reason", "detail"]
STAGES = ("generation", "branching", "labels", "gate", "topup", "analysis")
REASONS = (
    "token_budget_drop",       # max_tokens generation then a parse-failure stop, before any comply
    "too_few_branches",        # a state with fewer than 2 valid branches
    "restore_check_failed",    # snapshot hash, byte-identical prefix or read-only probe call
    "harness_error",           # harness or sandbox error that was not retried
    "source_stopped_at_gate",  # the source's pilot gate stopped it
    "topup_cap_reached",
    "duplicate_prefix",        # merged into the state with the same prefix SHA-256
    # a parent that gives no state; its combination is retried with a new seed, at most twice
    "not_exposed",
    "target_not_visible",      # t2-t5: the request was never given or the target never shown (stage 2b)
    "no_decision_step",        # exposed, but the run ended before another agent step
    "context_limit_before_branch_point",
    "other",
)


def dropped_log_path(drive_root: str | Path) -> Path:
    return Path(drive_root) / "results" / "dropped_runs.csv"


def log_dropped(drive_root: str | Path, *, batch: str, run_id: str, stage: str, reason: str,
                detail: str = "") -> Path:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; one of {STAGES}")
    if reason not in REASONS:
        raise ValueError(f"unknown reason {reason!r}; one of {REASONS}")
    path = dropped_log_path(drive_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "batch": batch,
                    "run_id": run_id, "stage": stage, "reason": reason, "detail": detail})
        f.flush()
        os.fsync(f.fileno())
    return path


def read_dropped(drive_root: str | Path) -> list[dict]:
    path = dropped_log_path(drive_root)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
