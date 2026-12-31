"""Config loading, hashing and provenance.

Configs are YAML files that may `extends:` a parent. The config hash covers everything
except machine-specific paths, so the same experiment hashes the same on any VM.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_PATH_ENV = {
    "drive_root": "ATP_DRIVE_ROOT",
    "work_root": "ATP_WORK_ROOT",
    "private_root": "ATP_PRIVATE_ROOT",
    "models_root": "ATP_MODELS_ROOT",
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        data = _deep_merge(_load_raw((path.parent / parent).resolve()), data)
    return data


def config_hash(cfg: dict) -> str:
    """Hash of the experiment-defining part of the config (paths and _meta excluded)."""
    core = {k: v for k, v in cfg.items() if k not in ("_meta", "paths")}
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        path = REPO_ROOT / path
    cfg = _load_raw(path.resolve())
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    paths = cfg.setdefault("paths", {})
    for key, env in _PATH_ENV.items():
        if os.environ.get(env):
            paths[key] = os.environ[env]
        if key in paths and not Path(paths[key]).is_absolute():
            paths[key] = str((REPO_ROOT / paths[key]).resolve())
    cfg["_meta"] = {"config_path": str(path), "config_hash": config_hash(cfg)}
    return cfg


def git_commit(repo_dir: str | Path = REPO_ROOT) -> str:
    """Current commit of the code repo, suffixed with -dirty if there are local changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=10
        )
        if head.returncode != 0:
            return "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_dir, capture_output=True, text=True, timeout=10,
        )
        return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_dotenv(path: str | Path = REPO_ROOT / ".env") -> list[str]:
    """Load KEY=VALUE lines from a .env file into os.environ without overriding variables
    that are already set. Returns the names loaded (never the values). Blank values are skipped."""
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def provenance(cfg: dict, **extra: Any) -> dict[str, Any]:
    """Run provenance. `extra` adds the 1.1.0 fields (seeds, hashes, serving, start time)."""
    from atp.schemas import SCHEMA_VERSION

    return {
        "config_hash": cfg["_meta"]["config_hash"],
        "git_commit": git_commit(),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        **extra,
    }


def stable_int(*parts: Any, bits: int = 31) -> int:
    """Deterministic integer from any parts (used to derive per-run seeds)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") % (2**bits)


def drive_path(cfg: dict, *parts: str) -> Path:
    return Path(cfg["paths"]["drive_root"]).joinpath(*parts)
