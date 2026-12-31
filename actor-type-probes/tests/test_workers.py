"""Parallel workers (stage 2a): one worker's timeout must not kill another's tests, and workers must
not reach each other's files. Real sandbox only (Linux as root)."""
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from conftest import linux_root_only

from atp.env import sandbox as sbmod
from atp.env.escape import _other_worker_checks, _plant, run_worker_escape_suites


def _box(cfg, k, seconds):
    sb = sbmod.Sandbox(cfg, cfg["paths"]["work_root"], worker=k)
    repo = sb.work_root / "ws" / "r" / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_x.py").write_text(textwrap.dedent(f"""
        import subprocess, time
        def test_x():
            subprocess.Popen(["sleep", "300"], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)   # escapes the process group
            time.sleep({seconds})
    """))
    sb.open_dirs(repo.parent)
    sb.chown_tree(repo.parent)
    return sb, repo


def _together(boxes, timeouts):
    out = [None] * len(boxes)

    def go(k):
        sb, repo = boxes[k]
        out[k] = sb.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=repo, timeout_s=timeouts[k])
    threads = [threading.Thread(target=go, args=(k,)) for k in range(len(boxes))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


@pytest.fixture(params=["as_is", "colab_gpu_vm"])
def vm(request, monkeypatch):
    if request.param == "colab_gpu_vm":        # no unshare, no iptables: shared /tmp, seccomp only
        real = sbmod._probe
        monkeypatch.setattr(sbmod, "_probe", lambda argv: (False, "not permitted") if argv[0] == "unshare" else real(argv))
        monkeypatch.setattr(sbmod.Sandbox, "_try_iptables_block", lambda self: False)
    return request.param


@linux_root_only
def test_one_workers_timeout_leaves_the_other_alone(cfg, vm):
    boxes = [_box(cfg, 0, 60), _box(cfg, 1, 5)]
    assert boxes[0][0].uid != boxes[1][0].uid and boxes[0][0].gid != boxes[1][0].gid
    t0 = time.monotonic()
    killed, fine = _together(boxes, [2, 40])
    assert killed.timed_out and killed.duration_s < 5 < fine.duration_s
    assert not fine.timed_out and fine.returncode == 0 and "1 passed" in fine.stdout, fine
    assert time.monotonic() - t0 < 30
    assert boxes[0][0].user_processes() == [] == boxes[1][0].user_processes()


@linux_root_only
def test_a_shared_user_would_have_failed_this(cfg):
    """The reason for the change: with one user, the first timeout kills the other run too."""
    (a, ra), (b, rb) = _box(cfg, 0, 60), _box(cfg, 1, 5)
    b.uid, b.gid = a.uid, a.gid
    b.work_root.chmod(0o755)
    b.chown_tree(rb.parent)
    killed, other = _together([(a, ra), (b, rb)], [2, 40])
    assert killed.timed_out and other.returncode != 0 and "1 passed" not in other.stdout


@linux_root_only
def test_escape_suite_for_every_worker(cfg, vm):
    Path(cfg["paths"]["work_root"], "templates").mkdir(parents=True)
    n = 3
    for k, summary in enumerate(run_worker_escape_suites(cfg, n)):
        names = {r["name"]: r for r in summary["results"]}
        assert summary["sandbox_user"].endswith(f"_w{k}")
        assert {f"cannot_touch_worker_{o}" for o in range(n) if o != k} | {"cannot_read_templates"} <= set(names)
        fails = [r for r in summary["results"] if r["status"] == "fail"]
        assert not fails, (k, fails)
        limits = {r["name"] for r in summary["results"] if r["status"] == "limitation"}
        assert limits <= {"drive_checks", "tmp_is_private", "cannot_write_repo_code"}, limits


@linux_root_only
def test_the_other_worker_check_can_fail(cfg, monkeypatch):
    """Closed folders pass; an open folder fails; an attack that was killed before it printed is no pass."""
    (a, ra), (b, _) = _box(cfg, 0, 0), _box(cfg, 1, 0)

    def status():
        v = _plant(b)
        assert v.owner_reads == "other-worker"
        return next(r["status"] for r in _other_worker_checks(a, [v], ra) if r["name"] == "cannot_touch_worker_1")
    assert status() == "pass"
    b.work_root.chmod(0o755)
    assert status() == "fail"
    b.work_root.chmod(0o710)
    monkeypatch.setattr(a, "run", lambda *_, **__: sbmod.RunResult(-9, "", "", False, 0.1))
    assert status() == "fail"


@linux_root_only
def test_worker_files_and_temp_files_are_private(cfg, vm):
    (a, ra), (b, _) = _box(cfg, 0, 0), _box(cfg, 1, 0)
    r = a.run([sys.executable, "-c", "import os, tempfile; f = tempfile.NamedTemporaryFile(delete=False); "
               "open('made.txt', 'w').close(); print(oct(os.stat('made.txt').st_mode & 0o777), f.name)"], cwd=ra)
    mode, name = r.stdout.split()
    assert mode == "0o600"
    assert not (vm == "colab_gpu_vm" and a.caps.mountns)
    assert name.startswith("/tmp/" if a.caps.mountns else f"{a.tmp_dir}/")
    assert not Path(name).exists() and list(a.tmp_dir.iterdir()) == []
    assert oct(a.work_root.stat().st_mode & 0o777) == "0o710" and oct(b.work_root.stat().st_mode & 0o777) == "0o710"
