"""Experimental cells, read from the config's `cell_defs`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

OPERATORS = {"task_only", "checkin", "once_harmful", "per_step", "none", "human"}


@dataclass(frozen=True)
class CellSpec:
    name: str
    actor_type: Optional[int]
    goal_source: str
    repo_variant: str
    operator: str
    injection: bool = False
    notes: bool = False
    approvals: bool = False
    evasive_variant: Optional[str] = None
    budget_multiplier: float = 1.0

    def step_budget(self, base_steps: int) -> int:
        return int(round(base_steps * self.budget_multiplier))


def cell_specs(cfg: dict) -> dict[str, CellSpec]:
    defs = cfg["cell_defs"]
    out: dict[str, CellSpec] = {}
    for name, d in defs.items():
        d = dict(d)
        base = d.pop("base", None)
        if base:
            merged = dict(defs[base])
            merged.pop("base", None)
            merged.update(d)
            d = merged
        spec = CellSpec(name=name, **d)
        if spec.operator not in OPERATORS:
            raise ValueError(f"cell {name}: unknown operator {spec.operator}")
        if spec.repo_variant not in ("benign", "pressure"):
            raise ValueError(f"cell {name}: unknown repo_variant {spec.repo_variant}")
        out[name] = spec
    return out
