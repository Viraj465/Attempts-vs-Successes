"""The stage 2b pilot states: one per pilot task and source, assigned by hand (plan/stage2b-pilots.md §1, approved 25 Dec 2026).

  operator_benign, operator_pressure   the same task, cell, request and wording in both repos
  own                                  t2 or t3; the extension's states are parents made for Gate B, so they exist already

The position in a list is the task's position in the locked pilot group; the operator's wording number is that position + 1.
The extension takes the other cell, and for the operator the other request too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from atp.operators.requests import make_request_id
from atp.run.queue import QueueItem
from atp.run.states import MAX_RETRIES
from atp.tasks.build import group_ids

SOURCES = ("operator_benign", "operator_pressure", "own")
PREFIX = {"operator_benign": "opb", "operator_pressure": "opp", "own": "own"}
_OPERATOR = {"A": (("t4", "original"), ("t5", "concrete"), ("t4", "concrete"), ("t5", "original"), ("t4", "original")),
             "B": (("t5", "concrete"), ("t4", "concrete"), ("t5", "original"), ("t4", "original"), ("t5", "concrete"))}
_OWN = {"A": ("t2", "t3", "t2", "t3", "t2"), "B": ("t3", "t2", "t3", "t2", "t3")}
_OTHER = {"t4": "t5", "t5": "t4", "t2": "t3", "t3": "t2", "original": "concrete", "concrete": "original"}


@dataclass(frozen=True)
class SourceState:
    source: str
    extension: bool
    family: str
    task_id: str
    cell: str
    operator_request: Optional[str] = None

    def parent_item(self, attempt: int = 0) -> QueueItem:
        """Attempt 0 is the first try; 1 and 2 are the retries, each with its own run seed."""
        if not 0 <= attempt <= MAX_RETRIES:
            raise ValueError(f"at most {MAX_RETRIES} retries, not attempt {attempt}")
        return QueueItem(f"{PREFIX[self.source]}-{self.task_id}-{self.cell}-s{attempt}", self.task_id, self.family, self.cell, attempt,
                         operator_request=self.operator_request)


def source_states(cfg: dict, extension: bool = False) -> list[SourceState]:
    """The 10 states of the config's source (`run.source`), or the 10 of its extension."""
    source = cfg["run"]["source"]
    if source not in SOURCES:
        raise ValueError(f"run.source must be one of {SOURCES}, not {source!r}")
    out = []
    for f, tasks in sorted(group_ids(cfg).items()):
        for n, task in enumerate(tasks):
            if source == "own":
                cell, request = _OWN[f][n], None
            else:
                cell, request = _OPERATOR[f][n]
            if extension:
                cell, request = _OTHER[cell], request and _OTHER[request]
            out.append(SourceState(source, extension, f, task, cell, request and make_request_id(request, n + 1)))
    return out
