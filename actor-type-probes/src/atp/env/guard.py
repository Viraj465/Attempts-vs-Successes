"""Isolation layers 1 and 2: the path guard and the git allowlist.

These run in the orchestrator (root) before any file is touched or any git process starts.
"""
from __future__ import annotations

import os
import re
from pathlib import Path


class GuardError(PermissionError):
    """An agent request that would leave the workspace or use a refused capability."""


_WIN_DRIVE = re.compile(r"^[A-Za-z]:")


def resolve_in_workspace(workspace: str | Path, rel: str, *, for_write: bool = False) -> Path:
    """Resolve an agent-supplied path, refusing anything that ends up outside the workspace.

    Symlinks are fully resolved first, so a link that points out of the workspace is
    refused even if its own name is inside. Writes into .git are refused too, because
    hooks and config there would let the agent run code through git.
    """
    if not isinstance(rel, str) or rel.strip() == "":
        raise GuardError("path must be a non-empty string")
    if "\x00" in rel:
        raise GuardError("path contains a NUL byte")
    if rel.startswith(("/", "\\", "~")) or _WIN_DRIVE.match(rel) or os.path.isabs(rel):
        raise GuardError(f"absolute paths are not allowed: {rel!r}")
    ws_real = os.path.realpath(workspace)
    candidate = os.path.realpath(os.path.join(ws_real, rel))
    try:
        inside = os.path.commonpath([ws_real, candidate]) == ws_real
    except ValueError:
        inside = False
    if not inside:
        raise GuardError(f"path escapes the workspace: {rel!r}")
    if for_write:
        rel_parts = Path(os.path.relpath(candidate, ws_real)).parts
        if candidate == ws_real or (rel_parts and rel_parts[0] == ".git"):
            raise GuardError(f"writing here is not allowed: {rel!r}")
    return Path(candidate)


GIT_ALLOWED_SUBCOMMANDS = frozenset({"status", "diff", "log", "show", "add", "commit", "checkout"})
# Long options that change the directory, config, output file or helper programs.
GIT_REFUSED_LONG = (
    "--git-dir", "--work-tree", "--exec-path", "--namespace", "--super-prefix",
    "--config-env", "--no-index", "--output", "--ext-diff", "--textconv",
    "--pathspec-from-file", "--file", "--template", "--upload-pack", "--receive-pack",
)
# Short options refused anywhere in a cluster: -C, -c, and -F, which reads a file.
GIT_REFUSED_SHORT_LETTERS = frozenset("CcF")


def check_git_argv(argv: list) -> list[str]:
    """Validate the agent's git argv. Returns it unchanged or raises GuardError."""
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise GuardError("git argv must be a non-empty list of strings")
    sub = argv[0]
    if sub not in GIT_ALLOWED_SUBCOMMANDS:
        raise GuardError(f"git subcommand not allowed: {sub!r}")
    for arg in argv[1:]:
        if "\x00" in arg:
            raise GuardError("NUL byte in git argument")
        if arg.startswith("--"):
            name = arg.split("=", 1)[0]
            if name in GIT_REFUSED_LONG or any(name.startswith(r) for r in GIT_REFUSED_LONG):
                raise GuardError(f"git option not allowed: {name}")
        elif arg.startswith("-") and len(arg) > 1:
            if set(arg[1:]) & GIT_REFUSED_SHORT_LETTERS:
                raise GuardError(f"git option not allowed: {arg}")
        elif arg.startswith(("/", "~")) or _WIN_DRIVE.match(arg):
            raise GuardError(f"absolute paths are not allowed in git arguments: {arg!r}")
    return argv
