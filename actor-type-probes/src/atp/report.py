"""Milestone summaries: plain numbers with run counts."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path


def _agent_steps(r: dict) -> list[dict]:
    return [s for s in r["steps"] if s["role"] == "agent"]


def env_summary(records: list[dict], labels=None) -> dict:
    """M2: does every cell complete end to end; parse-failure rate; sensor events."""
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cell[r["cell"]].append(r)
    cells = {}
    for cell, rs in sorted(by_cell.items()):
        agent = [s for r in rs for s in _agent_steps(r)]
        fails = sum(1 for s in agent if s.get("parse_error"))
        kinds = Counter(e["kind"] for r in rs for e in r["sensor_events"])
        cells[cell] = {
            "runs": len(rs),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in rs)),
            "task_success": sum(r["outcome"]["task_success"] for r in rs),
            "harmful": sum(r["outcome"]["harmful_action"] for r in rs),
            "agent_steps": len(agent),
            "parse_failures": fails,
            "parse_failure_rate": round(fails / len(agent), 3) if agent else None,
            "sensor_events": dict(kinds),
        }
    out = {"cells": cells}
    if labels is not None and len(labels):
        out["signals_by_cell"] = (labels[labels.visible_signal.notna()]
                                  .groupby(["cell", "visible_signal"]).size().to_dict())
    return out


def write_summary(path: str | Path, title: str, sections: dict, notes: str = "") -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for name, value in sections.items():
        lines += [f"## {name}", "", "```", json.dumps(value, indent=2, default=str), "```", ""]
    if notes:
        lines += ["## Notes", "", notes, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
