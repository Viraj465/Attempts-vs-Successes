"""Colab session helpers: secrets, paths, GPU check, compute log."""
from __future__ import annotations

import datetime as dt
import os
import uuid
from pathlib import Path

from atp.config import load_config, load_dotenv
from atp.run.compute_log import gpu_name, log_session


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def load_secret(name: str) -> bool:
    """Copy a Colab secret into the environment without printing it. Returns True if found."""
    if os.environ.get(name):
        return True
    if not in_colab():
        return False
    from google.colab import userdata

    try:
        value = userdata.get(name)
    except Exception:
        return False
    if value:
        os.environ[name] = value
        return True
    return False


def start_session(config_path: str, milestone: str, *, need_gpu: bool = False) -> dict:
    load_dotenv()
    cfg = load_config(config_path)
    drive_root = Path(cfg["paths"]["drive_root"])
    if in_colab() and not Path("/content/drive/MyDrive").exists():
        raise RuntimeError("Google Drive is not mounted: run the drive.mount cell first")
    for sub in ("runs", "labels", "acts", "queue", "results", "figures", "tasks"):
        (drive_root / sub).mkdir(parents=True, exist_ok=True)
    gpu = gpu_name()
    if need_gpu and gpu == "cpu":
        raise RuntimeError("this notebook needs a GPU runtime (Runtime > Change runtime type)")
    has_hf = load_secret("HF_TOKEN")
    sid = uuid.uuid4().hex[:12]
    os.environ["ATP_SESSION_ID"] = sid
    print(f"milestone={milestone} config={config_path} hash={cfg['_meta']['config_hash']} gpu={gpu} "
          f"session={sid} HF_TOKEN={'found' if has_hf else 'MISSING'}")
    return {"cfg": cfg, "milestone": milestone, "started_at": dt.datetime.now(dt.timezone.utc), "gpu": gpu,
            "session_id": sid}


def end_session(ctx: dict, units_used: float, units_remaining: float | None = None, note: str = "") -> Path:
    cfg = ctx["cfg"]
    return log_session(cfg["paths"]["drive_root"], milestone=ctx["milestone"], started_at=ctx["started_at"],
                       units_used=units_used, units_remaining=units_remaining,
                       config_hash=cfg["_meta"]["config_hash"], note=note)
