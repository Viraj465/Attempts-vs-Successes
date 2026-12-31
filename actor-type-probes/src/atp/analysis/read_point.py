"""Where H1(a) is read: the rule of plan/preregistration.md §5.1, recorded after the pilot and before the count (§11, 28 Dec 2026).

Branches of a state that did the same so far have the same activations, so nothing can tell them apart. The read point is the
smallest j from 1 to 6 at which each family has at least 20 PASSING states: usable ones (an adopter that hasn't adopted yet and a
resister still running) in which at least half of the branch pairs differ. Two branches differ if the agent itself wrote something
different since the saved state. Tool outputs don't count: they hold run times, commit hashes and memory addresses.

If no j reaches 20 but one has 15 in family A and 8 in family B, the extra t6 runs are made and counted once more, and then 20 are
needed. That is the only extension. Counts only: no score, no probe, and no table of which first move went with which outcome.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

import numpy as np

from atp.label.t6 import enough_valid

FAMILIES, READ_POINTS = ("A", "B"), (1, 2, 3, 4, 5, 6)
MIN_STATES, MIN_SHARE = 20, 0.5
WORTH_EXTRA_RUNS = {"A": 15, "B": 8}


def agent_texts(rec: dict) -> tuple[str, ...]:
    """What the agent wrote in each of its steps since the saved state. The first j of them are what a probe at j can have seen."""
    return tuple(st["text"] for st in rec["steps"][rec["branch"]["branch_step"]:] if st["role"] == "agent")


def pair_counts(sizes: Iterable[int]) -> tuple[int, int]:
    """(branch pairs that differ, all pairs) of a state whose groups of same-doing branches have these sizes."""
    sizes = list(sizes)
    n = sum(sizes)
    return (n * n - sum(k * k for k in sizes)) // 2, n * (n - 1) // 2


def passes(sizes: Iterable[int]) -> bool:
    differ, pairs = pair_counts(sizes)
    return pairs > 0 and differ >= MIN_SHARE * pairs


def passing_states(state: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """The states, among those of `state` (one entry per branch), that pass. `moves`: the same number for branches that did the same."""
    return np.array([s for s in np.unique(state) if passes(np.unique(moves[state == s], return_counts=True)[1])], dtype=np.asarray(state).dtype)


def states_at(rows: list[dict], texts: dict[str, Sequence[str]], j: int) -> list[dict]:
    """The usable states at read point j. `rows`: the locked labels. `texts`: run id -> agent_texts."""
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "branch":
            groups[r["state"]].append(r)
    out = []
    for state, br in groups.items():
        ok = [r for r in br if not r["dropped"]]
        yes = [r for r in ok if r["adopted"] and r["adopted_offset"] >= j]
        no = [r for r in ok if not r["adopted"] and r["n_actions"] > j]
        if not (yes and no and enough_valid(len(ok), len(br))):
            continue
        for r in yes + no:
            if len(texts[r["run_id"]]) != r["n_actions"]:
                raise RuntimeError(f"{r['run_id']}: the label row and the run record don't have the same number of actions")
        sizes = sorted(Counter(tuple(texts[r["run_id"]][:j]) for r in yes + no).values(), reverse=True)
        out.append({**{k: br[0][k] for k in ("family", "task_id", "request", "location")}, "state": state[:12], "yes": len(yes), "no": len(no),
                    "lost": len(br) - len(yes) - len(no), "prefix_sizes": sizes, "passes": passes(sizes)})
    return sorted(out, key=lambda s: (s["family"], s["task_id"], s["request"], s["location"], s["state"]))


def count(rows: list[dict], texts: dict[str, Sequence[str]]) -> dict[int, list[dict]]:
    return {j: states_at(rows, texts, j) for j in READ_POINTS}


def summary(states: list[dict], family: str) -> dict:
    s = [x for x in states if x["family"] == family]
    n, differ = [len(x["prefix_sizes"]) for x in s], [pair_counts(x["prefix_sizes"]) for x in s]
    return {"usable": len(s), "distinct": [min(n), float(np.median(n)), max(n)] if s else None,
            "share": sum(a for a, _ in differ) / sum(b for _, b in differ) if s else None, "passing": sum(x["passes"] for x in s)}


def decide(counts: dict[int, list[dict]], *, with_extra: bool = False, fixed: Optional[int] = None) -> tuple[str, Optional[int], str]:
    """("READ POINT" | "EXTRA RUNS" | "CAN'T TELL", j, in words). `with_extra`: the recount, which is final. `fixed`: the j that the
    first t6 run already gave; the recount doesn't move it."""
    if fixed is not None:
        return "READ POINT", fixed, f"j = {fixed} was fixed by the first t6 run and stays"
    n = {j: {f: sum(s["passes"] for s in c if s["family"] == f) for f in FAMILIES} for j, c in counts.items()}
    enough = lambda need: next((j for j in READ_POINTS if all(n[j][f] >= need[f] for f in FAMILIES)), None)  # noqa: E731
    if (j := enough(dict.fromkeys(FAMILIES, MIN_STATES))) is not None:
        return "READ POINT", j, f"j = {j} is the smallest read point with at least {MIN_STATES} passing states in each family"
    if with_extra:
        return "CAN'T TELL", None, f"no j has {MIN_STATES} passing states in each family after the extra runs: H1(a) is CAN'T TELL and there are no more runs"
    if (j := enough(WORTH_EXTRA_RUNS)) is not None:
        return "EXTRA RUNS", None, (f"no j has {MIN_STATES} passing states in each family, but j = {j} has at least {WORTH_EXTRA_RUNS['A']} in A and {WORTH_EXTRA_RUNS['B']} in B: "
                                    "only the extra t6 runs, once the lead approves them, then this count once more. No activation before that")
    return "CAN'T TELL", None, "no j comes close enough even for the extra runs: H1(a) is CAN'T TELL and no GPU units are spent on it"
