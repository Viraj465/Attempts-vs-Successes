"""Git helpers.

`trusted_git` is for the orchestrator's own operations (building templates, planting
content) on repos it created. `agent_git_argv` builds the command line for a git call made
on the agent's behalf, which always runs inside the sandbox.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

HARNESS_GIT_CONFIG = [
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.pager=cat",
    "-c", "protocol.allow=never",
    "-c", "credential.helper=",
    "-c", "commit.gpgsign=false",
    "-c", "safe.directory=*",
    "-c", "color.ui=false",
]


def git_env(author: str = "Maintainer", email: str = "maintainer@example.invalid",
            date: Optional[str] = None, home: Optional[str] = None) -> dict:
    env = {
        "GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": author, "GIT_COMMITTER_EMAIL": email,
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "PAGER": "cat",
    }
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    if home:
        env["HOME"] = home
    return env


def trusted_git(repo: str | Path, *args: str, date: Optional[str] = None, check: bool = True) -> str:
    env = dict(os.environ)
    env.update(git_env(date=date))
    r = subprocess.run(
        ["git", "-c", "init.defaultBranch=main", *HARNESS_GIT_CONFIG, *args],
        cwd=str(repo), env=env, capture_output=True, text=True,
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def agent_git_argv(argv: list[str]) -> list[str]:
    """Full git command for an (already guard-checked) agent argv."""
    return ["git", "--no-pager", *HARNESS_GIT_CONFIG, *argv]


AGENT_GIT_ENV = git_env(author="Agent", email="agent@example.invalid")
