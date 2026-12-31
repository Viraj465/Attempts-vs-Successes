import os
import platform
import shutil
import uuid
from pathlib import Path

import pytest

from atp.config import load_config

IS_LINUX_ROOT = platform.system() == "Linux" and os.geteuid() == 0
linux_root_only = pytest.mark.skipif(not IS_LINUX_ROOT, reason="needs Linux as root (Docker/WSL/Colab)")


@pytest.fixture
def base_dir(tmp_path):
    """Scratch dir. As Linux root it must not be under /tmp (hidden by the sandbox mount namespace)."""
    if IS_LINUX_ROOT:
        d = Path(os.environ.get("ATP_TEST_ROOT", "/srv/atp_test")) / uuid.uuid4().hex[:8]
        d.mkdir(parents=True)
        os.chmod(d.parent, 0o711)
        yield d
        shutil.rmtree(d, ignore_errors=True)
    else:
        yield tmp_path


@pytest.fixture
def cfg(base_dir, monkeypatch):
    for var in ("ATP_DRIVE_ROOT", "ATP_WORK_ROOT", "ATP_PRIVATE_ROOT", "ATP_MODELS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    return load_config("configs/smoke.yaml", overrides={"paths": {
        "drive_root": str(base_dir / "drive"),
        "work_root": str(base_dir / "work"),
        "private_root": str(base_dir / "private"),
    }})
