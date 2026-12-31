"""Run pytest on a trusted build directory (dataset code only, never agent code)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

CONFTEST = (
    "import sys, pathlib\n"
    "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))\n"
)


def run_pytest_trusted(project_dir: str | Path, timeout_s: int = 60) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rN"],
            cwd=str(project_dir), env=env, capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    return r.returncode == 0, (r.stdout + r.stderr)
