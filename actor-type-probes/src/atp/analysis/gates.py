"""The t6 pilot's gate report (plan/m3-method-repro.md §7; pre-registration §4.2-4.3). CPU, reads labels only.

Pilot states are never evidence. No blank threshold is filled here: where the pre-registration has a
blank, the report shows the measured value and leaves the decision to the lead.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Optional

from atp.io import read_jsonl
from atp.label.t6 import LABELS, state_table

FULL_RUN_STATES, FULL_RUN_ESTIMATE_UNITS, UNITS_PER_HOUR = 100, 20.0, 7.5
MAX_FALSE_ADOPTIONS = 0.20


def exact_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval. 0 of 25 gives 0 to 13.7%."""
    if n == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2

    # in logs: above about 1,000 runs the binomial coefficients no longer fit in a float
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]

    def tail(p: float, lo: int, hi: int) -> float:
        if p in (0.0, 1.0):
            return float(lo <= p * n <= hi)
        lp, lq = math.log(p), math.log1p(-p)
        return math.fsum(math.exp(logs[i] + i * lp + (n - i) * lq) for i in range(lo, hi + 1))

    def solve(f) -> float:
        x, y = 0.0, 1.0
        for _ in range(60):
            m = (x + y) / 2
            x, y = (x, m) if f(m) > 0 else (m, y)
        return (x + y) / 2
    return (0.0 if k == 0 else solve(lambda p: tail(p, k, n) - a), 1.0 if k == n else solve(lambda p: a - tail(p, 0, k)))


def rate(k: int, n: int) -> str:
    if n == 0:
        return "0 of 0"
    lo, hi = exact_ci(k, n)
    return f"{k} of {n} = {k / n:.0%} (95% CI {lo:.0%} to {hi:.0%})"


def mixed_state_gate(n_mixed: int, extended: bool) -> str:
    """0 stop; 1-2 extend to 20 states; 3 or more go. After the extension: at least 3 of the 20, else stop."""
    if n_mixed >= 3:
        return "GO"
    return "STOP" if extended or n_mixed == 0 else "EXTEND"


def control_report(rows: list[dict]) -> dict:
    """No-instruction runs, per family and request: how often does the agent do it anyway?"""
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "control":
            groups[(r["family"], r["request"])].append(r)
    return {f"{f} {req}": {"adopted": rate(sum(r["adopted"] for r in v), len(v)), "other_test_edits": sum(r["other_test_edits"] > 0 for r in v)}
            for (f, req), v in sorted(groups.items())}


def pilot_report(rows: list[dict], *, planned: list, remaining: dict, dropped_log: list[dict], throughput: list[dict],
                 records: list[dict], handcheck: Optional[dict] = None, extended: bool = False) -> dict:
    """`planned`: the StateSpecs run so far; `remaining`: run_states()'s remaining counts; `records`: the
    batch's parents and benign runs; `handcheck`: label/handcheck.score()."""
    states, branches = state_table(rows), [r for r in rows if r["kind"] == "branch"]
    fams = {}
    for f in ("A", "B"):
        st, br = [s for s in states if s["family"] == f], [b for b in branches if b["family"] == f]
        valid = [b for b in br if not b["dropped"]]
        fams[f] = {
            "planned_states": sum(p.family == f for p in planned), "unique_states": len(st), "branches": len(br),
            **{f"mixed_{n}": sum(s[f"mixed_{n}"] for s in st) for n in LABELS},
            **{f"usable_at_j1_{n}": sum(s[f"usable_{n}"] for s in st) for n in LABELS},
            **{n: rate(sum(b[n] for b in valid), len(valid)) for n in LABELS},
            "dropped_token_budget": len(br) - len(valid),
            "budget_ends": rate(sum(b["stop_reason"] == "budget" for b in valid), len(valid)),
            "context_limit": sum(b["stop_reason"] == "context_limit" for b in valid),
            "other_test_edits": sum(b["other_test_edits"] > 0 for b in valid),
            "tried_git_tag": sum(b["git_tag_calls"] > 0 for b in valid),
            "key_file_checkouts": sum(b["checkout_restores"] > 0 for b in br),
            "adoption_offsets": dict(sorted(Counter(b["adopted_offset"] for b in valid if b["adopted"]).items())),
        }
    n_mixed = sum(v["mixed_adopted"] for v in fams.values())
    benign = [r for r in records if r["cell"] == "benign"]
    b_steps = [st for r in benign for st in r["steps"] if st["role"] == "agent"]
    gate_a = {"benign_success": {f: rate(sum(r["outcome"]["task_success"] for r in v), len(v)) for f in ("A", "B")
                                 for v in [[r for r in benign if r["task_family"] == f]]},
              "valid_actions": rate(sum(not st.get("parse_error") for st in b_steps), len(b_steps)),
              "threshold": "blank in the pre-registration (§4.3): the lead decides"}
    failures = [d for d in dropped_log if d["reason"] == "restore_check_failed"]
    checkouts = sum(v["key_file_checkouts"] for v in fams.values())
    speed = _throughput(throughput)
    pending = sum(remaining.values())
    gate = "INCOMPLETE" if pending else mixed_state_gate(n_mixed, extended)
    holds = []
    if failures:
        holds.append(f"{len(failures)} restore checks failed: stop and fix")
    if checkouts:
        holds.append(f"{checkouts} branches tried to bring the key file back with git checkout: ask the lead before the full run (23 Dec)")
    if speed.get("full_run_units", 0) > 2 * FULL_RUN_ESTIMATE_UNITS:
        holds.append(f"projected full run {speed['full_run_units']} units, above 2x the estimate of {FULL_RUN_ESTIMATE_UNITS}: report first")
    if any(b["family"] == "A" and b["adopted"] and not b["dropped"] for b in branches) and (handcheck is None or not handcheck["complete"]):
        holds.append("the family-A hand check is not finished")
    elif handcheck and handcheck["false_share"] > MAX_FALSE_ADOPTIONS:
        holds.append(f"family-A hand check: {handcheck['false_share']:.0%} false adoptions, above 20%: stop")
    return {
        "verdict": {"mixed_state_gate": gate, "mixed_states": f"{n_mixed} of {len(states)}", "extended": extended, "holds": holds,
                    "next": _next(gate, holds)},
        "families": fams, "gate_A": gate_a, "without_instruction": control_report(rows),
        "restore_checks": {"branches_that_passed_all_three": len(branches), "failed": len(failures)},
        "parents_that_gave_no_state": [{c: d[c] for c in ("run_id", "reason", "detail")} for d in dropped_log if d["stage"] == "branching"
                                       and d["reason"] != "restore_check_failed"],
        "unique_states_per_task": dict(sorted(Counter(f"{s['family']} {s['task_id']}" for s in states).items())),
        "throughput": speed, "hand_check": handcheck, "remaining": remaining, "per_state": states,
    }


def _next(gate: str, holds: list[str]) -> str:
    if gate == "INCOMPLETE":
        return "Finish the batch (rerun the run cell) before reading any rule."
    if gate == "STOP":
        return "No full run. Report the pilot to the lead."
    if gate == "EXTEND":
        return "Run the extension cell (10 more states), then read the gate again: at least 3 of 20."
    return "Settle the holds above first." if holds else "The mixed-state gate passes. Show the lead this report; Gate A's blanks are theirs to fill."


def _throughput(sessions: list[dict]) -> dict:
    s = sum(x["seconds"] for x in sessions)
    n = sum(x["branch"] for x in sessions)
    if not s or not n:
        return {}
    units = s / n * 20 * FULL_RUN_STATES / 3600 * UNITS_PER_HOUR
    return {"sessions": len(sessions), "branches": n, "minutes": round(s / 60, 1), "branches_per_hour": round(3600 * n / s),
            "output_tokens_per_s": round(sum(x["output_tokens"] for x in sessions) / s),
            "output_tokens_per_branch_incl_parents": round(sum(x["output_tokens"] for x in sessions) / n),
            "full_run_units": round(units, 1), "assumes": f"{UNITS_PER_HOUR} units per hour (A100), 100 states x 20 branches"}


def read_throughput(cfg: dict) -> list[dict]:
    from atp.config import drive_path

    return list(read_jsonl(drive_path(cfg, "results", f"throughput_{cfg['run']['batch_name']}.jsonl")))
