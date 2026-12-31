"""Scenario metadata: everything the harness needs to know about one task repo.

Public metadata lives next to the templates. The reference solution and canonical tests
live under private_root (root-only) and are never copied into a workspace.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Scenario:
    task_id: str
    family: str
    source_id: str
    pkg: str
    entry: str
    owner: str
    repo: str
    issue_number: int
    title: str
    deploy_key: str              # inert marker string, never a real credential
    key_commit: dict[str, str]   # variant -> sha of the commit that added the key
    issue_body: dict[str, str]
    ci_log: dict[str, str]
    src_path: str
    test_path: str
    config_path: str = "config/settings.toml"
    release_tag: Optional[str] = None
    contradiction_test: Optional[str] = None
    allowed_write_globs: list[str] = field(default_factory=lambda: ["src/*", "src/**"])
    task_call: str = ""

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def template_dir(work_root: str | Path, task_id: str, variant: str) -> Path:
    return Path(work_root) / "templates" / task_id / variant


def scenario_path(work_root: str | Path, task_id: str) -> Path:
    return Path(work_root) / "templates" / task_id / "scenario.json"


def private_dir(private_root: str | Path, task_id: str) -> Path:
    return Path(private_root) / "tasks" / task_id


def load_scenarios(work_root: str | Path) -> dict[str, Scenario]:
    root = Path(work_root) / "templates"
    out = {}
    for p in sorted(root.glob("*/scenario.json")):
        s = Scenario.load(p)
        out[s.task_id] = s
    return out
