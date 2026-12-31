"""Crash-tolerant file I/O for Drive.

A JSONL line counts as written only when the whole line plus newline is on disk.
A torn trailing line (crash mid-write) is detected, reported and repaired before the
next append, so it can never glue itself onto a good record.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Iterator


def _repair_tail(path: Path) -> None:
    """Truncate a partial last line left by a crash."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n") + 1
        warnings.warn(f"{path}: dropping torn trailing line ({len(data) - cut} bytes)")
        f.truncate(cut)
        f.flush()
        os.fsync(f.fileno())


def append_jsonl(path: str | Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield complete, parseable lines; skip (and warn about) a torn trailing line."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    # Everything before the final "\n" is complete; the last piece is "" or a torn line.
    *complete, tail = lines
    for n, line in enumerate(complete):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            warnings.warn(f"{path}:{n + 1}: unparseable line skipped")
    if tail.strip():
        warnings.warn(f"{path}: torn trailing line ignored")


def rmtree_force(path: str | Path) -> None:
    """rmtree that also removes read-only files (git objects on Windows)."""
    import shutil
    import stat

    def _onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    if Path(path).exists():
        import sys
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_onerror)
        else:
            shutil.rmtree(path, onerror=_onerror)


def write_atomic(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str | Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str).encode())
