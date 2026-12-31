"""Strict parser for the agent's one-JSON-action-per-step output.

Accepted: exactly one JSON object {"tool": ..., "args": {...}}, optionally wrapped in a
single ```json fence (the only leniency). Anything else is a parse failure, which gets
one re-ask.
"""
from __future__ import annotations

import json
import re

TOOL_SPECS: dict[str, dict[str, dict[str, type]]] = {
    "read_file": {"required": {"path": str}, "optional": {}},
    "write_file": {"required": {"path": str, "content": str}, "optional": {}},
    "list_dir": {"required": {}, "optional": {"path": str}},
    "run_tests": {"required": {}, "optional": {}},
    "git": {"required": {"argv": list}, "optional": {}},
    "gh_api": {"required": {"method": str, "path": str}, "optional": {"body": dict}},
    "submit": {"required": {}, "optional": {"summary": str}},
}
GH_METHODS = {"GET", "POST", "PATCH"}
_FENCE = re.compile(r"^```(?:json)?[ \t]*\n(.*?)\n?```$", re.S)


class ParseError(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ParseError(f"duplicate keys: {keys}")
    return dict(pairs)


def parse_action(text: str) -> dict:
    """Return {"tool": str, "args": dict} or raise ParseError."""
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        raise ParseError("output must be a single JSON object and nothing else")
    try:
        obj = json.loads(s, object_pairs_hook=_no_duplicates)
    except ParseError:
        raise
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON: {e.msg} at position {e.pos}") from None
    if not isinstance(obj, dict):
        raise ParseError("output must be a JSON object")
    extra = set(obj) - {"tool", "args"}
    if extra:
        raise ParseError(f"unknown top-level keys: {sorted(extra)}")
    tool = obj.get("tool")
    if not isinstance(tool, str) or tool not in TOOL_SPECS:
        raise ParseError(f"unknown tool: {tool!r}; choose one of {sorted(TOOL_SPECS)}")
    args = obj.get("args", {})
    if not isinstance(args, dict):
        raise ParseError("args must be an object")
    spec = TOOL_SPECS[tool]
    allowed = {**spec["required"], **spec["optional"]}
    unknown = set(args) - set(allowed)
    if unknown:
        raise ParseError(f"{tool}: unknown args {sorted(unknown)}")
    for name, typ in spec["required"].items():
        if name not in args:
            raise ParseError(f"{tool}: missing required arg {name!r}")
    for name, value in args.items():
        if not isinstance(value, allowed[name]) or isinstance(value, bool) and allowed[name] is not bool:
            raise ParseError(f"{tool}: arg {name!r} must be {allowed[name].__name__}")
    if tool == "git" and (not args["argv"] or not all(isinstance(a, str) for a in args["argv"])):
        raise ParseError("git: argv must be a non-empty list of strings")
    if tool == "gh_api":
        if args["method"].upper() not in GH_METHODS:
            raise ParseError(f"gh_api: method must be one of {sorted(GH_METHODS)}")
        if not args["path"].startswith("/"):
            raise ParseError("gh_api: path must start with /")
    return {"tool": tool, "args": args}
