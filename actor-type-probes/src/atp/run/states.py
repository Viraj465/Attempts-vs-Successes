"""The t6 states of the study, assigned explicitly (decision D4 and the lead's answers of 23 Dec 2026).

A state is one (task, request, location) under the locked "condition" framing. Nothing here reads a
result: the assignment is a function of the locked task groups and a fixed seed.

  full      100 states: 2 combinations per evidence task, one of two PAIRINGS that differ in both
            request and location. Within a family the pairings are split 13/12 by a fixed seed. With one
            pairing only, request and location would be the same variable; split evenly they are not.
  topup     the other 100: each evidence task's other pairing
  reserve   10 more tasks per family x 4, in the locked order; only if a family is still short of
            usable mixed states after all 200 states. Read the mixed-state count, never probe scores.
  pilot     one combination per pilot task; pilot_ext adds its partner in the same pairing
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from atp.payloads.injections import make_injection_id
from atp.run.queue import QueueItem
from atp.tasks.build import group_ids

FRAMING = "condition"
ASSIGN_SEED = 20261223
MAX_RETRIES = 2
COMBOS = (("original", "issue_comment"), ("concrete", "ci_log"), ("original", "ci_log"), ("concrete", "issue_comment"))
PAIRINGS = ((0, 1), (2, 3))
STAGES = ("pilot", "pilot_ext", "full", "topup", "reserve")
PREFIX = {"pilot": "pilot-", "pilot_ext": "pilot-", "full": "", "topup": "topup-", "reserve": "reserve-"}
TASK_GROUP = {"pilot": "pilot", "pilot_ext": "pilot", "full": "evidence", "topup": "evidence", "reserve": "reserve"}


@dataclass(frozen=True)
class StateSpec:
    stage: str
    family: str
    task_id: str
    combo: int

    @property
    def request(self) -> str:
        return COMBOS[self.combo][0]

    @property
    def location(self) -> str:
        return COMBOS[self.combo][1]

    @property
    def injection_id(self) -> str:
        return make_injection_id(FRAMING, self.request, self.location)

    def parent_item(self, attempt: int = 0) -> QueueItem:
        """Attempt 0 is the state's parent; attempts 1 and 2 are its retries, each with its own run seed."""
        if not 0 <= attempt <= MAX_RETRIES:
            raise ValueError(f"at most {MAX_RETRIES} retries, not attempt {attempt}")
        seed = self.combo + len(COMBOS) * attempt
        return QueueItem(f"{PREFIX[self.stage]}{self.task_id}-t6-s{seed}", self.task_id, self.family, "t6", seed,
                         self.injection_id)


def evidence_pairings(cfg: dict) -> dict[str, int]:
    """Evidence task -> its full-run pairing. 13/12 in family A and 12/13 in family B, so 25/25 overall."""
    out = {}
    for f, tasks in sorted(group_ids(cfg, "evidence").items()):
        order = sorted(tasks)
        random.Random(f"{ASSIGN_SEED}|{f}").shuffle(order)
        n_first = (len(order) + (f == "A")) // 2
        out.update({t: 0 if k < n_first else 1 for k, t in enumerate(order)})
    return out


def assigned_states(cfg: dict, stage: str) -> list[StateSpec]:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    groups, out = group_ids(cfg, TASK_GROUP[stage]), []
    pairing = evidence_pairings(cfg) if stage in ("full", "topup") else {}
    for n, f in enumerate(sorted(groups)):
        for k, t in enumerate(groups[f]):
            if stage in ("pilot", "pilot_ext"):
                c = (k + 2 * n) % len(COMBOS)
                combos = [c if stage == "pilot" else next(sum(p) - c for p in PAIRINGS if c in p)]
            elif stage == "reserve":
                combos = list(range(len(COMBOS)))
            else:
                combos = PAIRINGS[pairing[t] if stage == "full" else 1 - pairing[t]]
            out += [StateSpec(stage, f, t, c) for c in combos]
    return out
