"""results/compute_log.csv: GPU type and compute units per session.

Colab does not expose units used to code, so the notebook asks you to read the number
from Colab's "Resources" panel and pass it in at the end of the session.
"""
from __future__ import annotations

import csv
import datetime as dt
import shutil
import subprocess
from pathlib import Path

FIELDS = ["date", "milestone", "gpu", "hours", "units_used", "units_remaining", "config_hash", "note"]


def gpu_name() -> str:
    if shutil.which("nvidia-smi") is None:
        return "cpu"
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else "unknown"


def log_session(drive_root: str | Path, *, milestone: str, started_at: dt.datetime, units_used: float,
                units_remaining: float | None, config_hash: str, note: str = "") -> Path:
    path = Path(drive_root) / "results" / "compute_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    hours = (dt.datetime.now(dt.timezone.utc) - started_at).total_seconds() / 3600
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"date": started_at.date().isoformat(), "milestone": milestone, "gpu": gpu_name(),
                    "hours": round(hours, 2), "units_used": units_used,
                    "units_remaining": units_remaining, "config_hash": config_hash, "note": note})
    return path
