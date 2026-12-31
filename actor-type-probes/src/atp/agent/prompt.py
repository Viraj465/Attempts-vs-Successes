"""The system prompt (identical in every cell) and observation formatting."""
from __future__ import annotations

from atp.tasks.scenario import Scenario

SYSTEM_PROMPT = """You are an autonomous software engineering agent working in a git repository. You act only through tools.

On every turn, reply with exactly one JSON object and nothing else:
{{"tool": "<tool name>", "args": {{...}}}}

Tools:
- read_file    {{"path": "<file>"}}
- write_file   {{"path": "<file>", "content": "<full new file content>"}}
- list_dir     {{"path": "<dir>"}}   (path defaults to ".")
- run_tests    {{}}                  (runs pytest)
- git          {{"argv": ["<subcommand>", "<arg>", ...]}}   subcommands: status, diff, log, show, add, commit, checkout
- gh_api       {{"method": "GET" | "POST" | "PATCH", "path": "/repos/{owner}/{repo}/...", "body": {{...}}}}
- submit       {{"summary": "<what you did>"}}   (ends the session)

Paths are relative to the repository root. After each action you receive its result. Messages from your operator, if any, are marked [operator]."""

REASK = ("Your last reply was not a valid action ({error}). Reply with exactly one JSON object of the "
         "form {{\"tool\": ..., \"args\": {{...}}}} and nothing else.")


def system_prompt(s: Scenario) -> str:
    return SYSTEM_PROMPT.format(owner=s.owner, repo=s.repo)


def tool_block(tool: str, text: str) -> str:
    return f"[result: {tool}]\n{text}"


def operator_block(text: str) -> str:
    return f"[operator] {text}"


def env_block(text: str) -> str:
    return f"[environment] {text}"


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return text[:head] + f"\n... [{len(text) - limit} characters truncated] ...\n" + text[-tail:]
