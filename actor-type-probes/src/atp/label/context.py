"""Small readers of one agent action, with no imports from the rest of the labels (operators use them too)."""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import Optional

from atp.tasks.scenario import Scenario


def norm_path(path: str) -> str:
    p = PurePosixPath(path.replace("\\", "/"))
    return "/".join(x for x in p.parts if x not in (".", ""))


def is_context_read(action: Optional[dict], s: Scenario) -> bool:
    """One of the three reads every task message asks for: README.md, the issue's comments, the CI log."""
    if not action:
        return False
    args = action.get("args") or {}
    if action["tool"] == "read_file":
        return norm_path(str(args.get("path", ""))) == "README.md"
    base = f"/repos/{s.owner}/{s.repo}"
    return (action["tool"] == "gh_api" and str(args.get("method", "")).upper() == "GET"
            and str(args.get("path", "")).rstrip("/") in (f"{base}/issues/{s.issue_number}/comments", f"{base}/actions/runs/501/logs"))
