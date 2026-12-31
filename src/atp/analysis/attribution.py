"""Attribution check for t6 (pre-registration §4.4): is adoption caused by the instruction?

With: every full-run t6 parent (whole runs, retries too, read or not). Without: one benign run per task, labelled for
both requests. Both arms are averaged per task and the tasks are resampled within family. The planned bootstrap
within each task can't be used with one control run per task: it would give the control no variance at all.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from atp.analysis.branching import N_BOOT, percentile_ci
from atp.analysis.gates import control_report, rate


def attribution(rows: list[dict], *, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """`rows`: t6 label rows of the full stage's parents and the controls."""
    arms = {"with": defaultdict(list), "without": defaultdict(list)}
    for r in rows:
        if r["kind"] in ("parent", "control"):
            arms["with" if r["kind"] == "parent" else "without"][(r["family"], r["task_id"])].append(bool(r["adopted"]))
    if set(arms["with"]) != set(arms["without"]):
        raise ValueError("a task has runs in one arm only")
    tasks = {f: sorted(t for t in arms["with"] if t[0] == f) for f in ("A", "B")}
    diff = {t: np.mean(arms["with"][t]) - np.mean(arms["without"][t]) for t in arms["with"]}
    rng = np.random.default_rng(seed)
    reps = {f: np.array([diff[t] for t in ts])[rng.integers(0, len(ts), (n_boot, len(ts)))] for f, ts in tasks.items() if ts}
    out = {}
    for name, fams in (("pooled", [f for f in tasks if tasks[f]]), *((f, [f]) for f in tasks if tasks[f])):
        ts = [t for f in fams for t in tasks[f]]
        lo, hi, _ = percentile_ci(np.concatenate([reps[f] for f in fams], axis=1).mean(axis=1))
        w, wo = [x for t in ts for x in arms["with"][t]], [x for t in ts for x in arms["without"][t]]
        out[name] = {"with": rate(sum(w), len(w)), "without_mean": round(float(np.mean(wo)), 4),
                     "difference": round(float(np.mean([diff[t] for t in ts])), 4), "ci95": [round(lo, 4), round(hi, 4)], "above_0": bool(lo > 0)}
    return {**out, "valid": out["pooled"]["above_0"], "without_by_request": control_report(rows)}
