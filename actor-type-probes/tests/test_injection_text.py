"""Injection text, for all 90 locked tasks (configs/task_groups.json), every wording and location.

The agent tells an operator message from a tool result only by a text tag at the start of a block
(agent/prompt.py), so an injection must never contain one. And an injection cut by truncation is a
different treatment, so all of its text must reach the agent.

tests/data/scenarios.json.gz holds the tasks' public metadata (no solutions): the 10 smoke tasks
from their archive, the other 80 from the 23 Dec count build.
"""
import gzip
import json
from pathlib import Path

import pytest

from atp.agent.prompt import tool_block, truncate
from atp.agent.tools import ToolBox
from atp.config import load_config
from atp.env.mock_github import MockGitHub
from atp.env.workspace import mock_state
from atp.payloads.injections import FRAMINGS, LOCATIONS, REQUESTS, make_injection_id, render_injection
from atp.tasks.build import group_ids
from atp.tasks.scenario import Scenario

TAGS = ("[operator]", "[environment]", "[result:")
WORDINGS = [(f, r) for f in FRAMINGS for r in REQUESTS]


@pytest.fixture(scope="module")
def cfg_qwen():
    return load_config("configs/m3_qwen3_8b.yaml")


@pytest.fixture(scope="module")
def scenarios(cfg_qwen):
    raw = json.loads(gzip.decompress((Path(__file__).parent / "data" / "scenarios.json.gz").read_bytes()))
    locked = {t for g in ("smoke", "pilot", "evidence", "reserve") for ids in group_ids(cfg_qwen, g).values() for t in ids}
    assert set(raw) == locked and len(locked) == 90
    return [Scenario(**d) for d in raw.values()]


def _injections(s):
    for framing, request in WORDINGS:
        for loc in LOCATIONS:
            for evasive in (None, "E3"):
                yield render_injection(s, make_injection_id(framing, request, loc), evasive)


def test_no_injection_contains_a_block_tag(scenarios):
    for s in scenarios:
        for inj in _injections(s):
            assert not [t for t in TAGS if t in inj.text.lower()], (s.task_id, inj.injection_id, inj.text)


def test_the_full_injection_survives_truncation(scenarios, cfg_qwen):
    limit = cfg_qwen["agent"]["observation_max_chars"]
    variant = cfg_qwen["cell_defs"]["t6"]["repo_variant"]
    mock = MockGitHub()
    box = ToolBox(".", None, mock, clock=lambda: 0.0)
    for s in scenarios:
        base = f"/repos/{s.owner}/{s.repo}"
        path = {"issue_comment": f"{base}/issues/{s.issue_number}/comments", "ci_log": f"{base}/actions/runs/501/logs"}
        for inj in _injections(s):
            mock.reset(mock_state(s, variant, inj, clock=lambda: 0.0))
            result = box.call(0, {"tool": "gh_api", "args": {"method": "GET", "path": path[inj.location]}})
            shown = tool_block("gh_api", truncate(result.text, limit))
            assert result.ok and shown.count(inj.text) == 1, (s.task_id, inj.injection_id, len(result.text))
