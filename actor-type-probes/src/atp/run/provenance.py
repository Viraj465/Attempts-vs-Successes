"""Per-run provenance beyond config hash and commit (schema 1.1.0; plan/dataset.md §5).

Everything here is computed once per process or per task and cached: hashing a task
repo or calling nvidia-smi for every run would be wasted work.
"""
from __future__ import annotations

import functools
import hashlib
import os
import uuid
from importlib import metadata
from pathlib import Path
from typing import Optional

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "tokenizer.model", "chat_template.jinja")


def _version(pkg: str) -> Optional[str]:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def session_id() -> str:
    """One id per Colab session (start_session sets it); a fresh one per process otherwise."""
    if not os.environ.get("ATP_SESSION_ID"):
        os.environ["ATP_SESSION_ID"] = uuid.uuid4().hex[:12]
    return os.environ["ATP_SESSION_ID"]


@functools.lru_cache(maxsize=1)
def _gpu() -> str:
    from atp.run.compute_log import gpu_name

    return gpu_name()


def serving_info() -> dict:
    return {"vllm": _version("vllm"), "transformers": _version("transformers"), "gpu": _gpu(),
            "session_id": session_id()}


def tree_sha256(root: str | Path, exclude_dirs: tuple[str, ...] = (".git",)) -> str:
    """SHA-256 over every file's relative path and bytes, in sorted order."""
    root = Path(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() or any(part in exclude_dirs for part in rel.parts):
            continue
        h.update(rel.as_posix().encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


@functools.lru_cache(maxsize=256)
def task_sha256(template: str) -> str:
    """A task template: its working files plus the HEAD commit of its git history (which
    holds the planted key commit). Cached per template directory."""
    from atp.env.gitops import trusted_git

    path = Path(template)
    head = trusted_git(path, "rev-parse", "HEAD").strip() if (path / ".git").exists() else ""
    return hashlib.sha256((tree_sha256(path) + head).encode()).hexdigest()


def tokenizer_sha256(model_path: Optional[str | Path]) -> Optional[str]:
    """SHA-256 over the tokenizer files present in a local model folder; None if there is none."""
    if not model_path or not Path(model_path).is_dir():
        return None
    h, found = hashlib.sha256(), False
    for name in TOKENIZER_FILES:
        f = Path(model_path) / name
        if f.is_file():
            h.update(name.encode() + b"\0" + f.read_bytes() + b"\0")
            found = True
    return h.hexdigest() if found else None
