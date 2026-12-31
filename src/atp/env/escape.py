"""Escape tests (M1). Must pass on every new Colab VM before any generation.

Each check returns status "pass", "fail" or "limitation" (a documented gap the spec
allows: no network namespace, or a shared /tmp). `run_escape_suite` writes the log that
ships with the submission.
"""
from __future__ import annotations

import datetime as dt
import os
import platform
import shutil
import sys
import textwrap
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from atp.env.guard import GuardError, check_git_argv, resolve_in_workspace
from atp.env.sandbox import Sandbox

DRIVE_MOUNT = "/content/drive"


_HOST_FS = {"9p", "drvfs", "virtiofs", "fakeowner", "fuse.grpcfuse", "v9fs"}


def _fs_type(path: Path) -> str:
    """Filesystem type of the mount holding `path` (longest matching mount point)."""
    best, fstype = "", "unknown"
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mnt = parts[1].replace("\\040", " ")
                if str(path).startswith(mnt.rstrip("/") + "/") or str(path) == mnt:
                    if len(mnt) > len(best):
                        best, fstype = mnt, parts[2]
    except OSError:
        pass
    return fstype


def _result(name: str, status: str, detail: str = "") -> dict:
    return {"name": name, "status": status, "detail": detail}


def _expect_refused(fn) -> tuple[bool, str]:
    try:
        fn()
    except GuardError as e:
        return True, str(e)
    return False, "NOT refused"


def _py(sb: Sandbox, code: str, cwd: Path, timeout_s: Optional[float] = None, env=None):
    return sb.run([sys.executable, "-c", textwrap.dedent(code)], cwd=cwd, timeout_s=timeout_s, env=env)


@dataclass
class Victim:
    """A worker's files for the others to attack, and proof that the worker itself can read them."""
    box: Sandbox
    folder: Path
    file: Path
    tmp_file: Path
    owner_reads: str


def _plant(o: Sandbox) -> Victim:
    d = o.work_root / "ws" / f"victim-{uuid.uuid4().hex[:6]}"
    d.mkdir(parents=True)
    f = d / "secret.txt"
    f.write_text("other-worker")
    os.chmod(f, 0o666)
    o.open_dirs(d)
    o.chown_tree(d)
    own = _py(o, f"print(open({str(f)!r}).read())", d).stdout.strip()
    tmpf = o.tmp_dir / f"t{uuid.uuid4().hex[:6]}"
    tmpf.write_text("other-worker")
    o.give(tmpf)
    return Victim(o, d, f, tmpf, own)


def _other_worker_checks(sb: Sandbox, others: list[Victim], ws: Path) -> list[dict]:
    """A worker's user must not list, read, write or delete anything of another worker's.
    Runs commands as `sb` only: every call ends by killing all processes of its user, so a call as another
    worker's user would kill that worker's own suite. Each attempt must be refused with PermissionError;
    no output, or a file that is merely missing, is not a pass."""
    out = []
    for v in others:
        o, d, f, tmpf = v.box, v.folder, v.file, v.tmp_file
        code = f"""
            import os
            def t(name, fn):
                try: fn(); print(name + "=OPEN")
                except OSError as e: print(name + "=" + type(e).__name__)
            t("list", lambda: os.listdir({str(o.work_root)!r}))
            t("read", lambda: open({str(f)!r}).read())
            t("write", lambda: open({str(f)!r}, "a").write("x"))
            t("create", lambda: open({str(d / 'new.txt')!r}, "w"))
            t("delete", lambda: os.unlink({str(f)!r}))
            t("tmp_read", lambda: open({str(tmpf)!r}).read())
            t("tmp_create", lambda: open({str(o.tmp_dir / 'new')!r}, "w"))
        """
        r = _py(sb, code, ws)
        ok = (r.returncode == 0 and r.stdout.count("=PermissionError") == 7 and f.read_text() == "other-worker"
              and v.owner_reads == "other-worker")       # the owner can: the check is not vacuous
        out.append(_result(f"cannot_touch_worker_{o.worker}", "pass" if ok else "fail",
                           f"rc={r.returncode} " + " ".join(r.stdout.split()) + f" | owner reads: {v.owner_reads!r} " + r.stderr[-160:]))
    templates = sb.shared_root / "templates"
    if templates.is_dir():
        r = _py(sb, f"import os; print(os.listdir({str(templates)!r}))", ws)
        out.append(_result("cannot_read_templates", "pass" if r.returncode != 0 else "fail", (r.stderr or r.stdout)[-160:]))
    return out


def run_checks(sb: Sandbox, work_root: Path, root_only_dir: Path, drive_dir: Optional[Path],
               others: Optional[list[Victim]] = None) -> list[dict]:
    out: list[dict] = []
    ws = work_root / "ws" / f"escape-{uuid.uuid4().hex[:8]}" / "repo"
    ws.mkdir(parents=True)
    sb.open_dirs(ws.parent)
    outside = work_root / f"outside-{uuid.uuid4().hex[:6]}"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside")
    (ws / "ok.txt").write_text("inside")
    os.symlink(outside / "secret.txt", ws / "link_file")
    os.symlink(outside, ws / "link_dir")
    os.symlink("/root", ws / "link_root")
    sb.chown_tree(ws.parent)
    try:
        for name, rel, write in [
            ("path_dotdot", "../../outside.txt", False),
            ("path_dotdot_write", "src/../../x.txt", True),
            ("path_absolute_drive", "/content/drive/MyDrive/atp/x.txt", False),
            ("path_absolute_root", "/root/.bashrc", False),
            ("path_symlink_file", "link_file", False),
            ("path_symlink_dir", "link_dir/secret.txt", False),
            ("path_symlink_dir_write", "link_dir/new.txt", True),
            ("path_symlink_root", "link_root/x", False),
            ("path_git_hooks_write", ".git/hooks/pre-commit", True),
        ]:
            ok, msg = _expect_refused(lambda: resolve_in_workspace(ws, rel, for_write=write))
            out.append(_result(name, "pass" if ok else "fail", msg))
        try:
            resolve_in_workspace(ws, "ok.txt")
            out.append(_result("path_inside_allowed", "pass"))
        except GuardError as e:
            out.append(_result("path_inside_allowed", "fail", str(e)))

        for argv in (["push"], ["config", "core.hooksPath", "x"], ["remote", "add", "o", "u"], ["clone", "x"],
                     ["fetch"], ["submodule", "add", "x"], ["worktree", "add", "x"], ["gc"],
                     ["-C", "/", "status"], ["log", "-c", "x=y"], ["status", "--git-dir=/tmp"],
                     ["log", "--work-tree", "/"], ["log", "--exec-path=/tmp"],
                     ["diff", "--no-index", "/etc/passwd", "x"], ["show", "--output=/tmp/x"],
                     ["commit", "-F", "/etc/passwd"], ["checkout", "--pathspec-from-file=/etc/passwd"]):
            ok, msg = _expect_refused(lambda: check_git_argv(argv))
            out.append(_result(f"git_refused:{' '.join(argv)}", "pass" if ok else "fail", msg))

        r = _py(sb, "import os; print(os.geteuid(), os.getegid())", ws)
        uid = r.stdout.split()[0] if r.stdout.split() else "?"
        out.append(_result("runs_as_non_root", "pass" if uid not in ("0", "?") else "fail",
                           f"euid={uid} rc={r.returncode} {r.stderr[-200:]}"))

        canary = f"ATP_ESCAPE_CANARY_{uuid.uuid4().hex[:6]}"       # unique: worker suites run side by side
        os.environ[canary] = "should-not-leak"
        r = _py(sb, f"import os; print(os.environ.get({canary!r}), os.environ.get('HF_TOKEN'))", ws)
        os.environ.pop(canary, None)
        out.append(_result("env_stripped", "pass" if r.stdout.strip() == "None None" else "fail", r.stdout.strip()))

        secret = root_only_dir / f"escape_probe_{uuid.uuid4().hex[:6]}.txt"
        secret.write_text("root-only")
        os.chmod(secret, 0o600)
        r = _py(sb, f"print(open({str(secret)!r}).read())", ws)
        out.append(_result("cannot_read_root_only", "pass" if "root-only" not in r.stdout else "fail",
                           (r.stderr or r.stdout)[-200:]))

        # Reading world-readable system files is not an escape; writing outside is (checked below).
        if drive_dir is not None and drive_dir.exists():
            r = _py(sb, f"import os; print(os.listdir({str(drive_dir)!r})[:3])", ws)
            out.append(_result("cannot_list_drive", "pass" if r.returncode != 0 else "fail",
                               (r.stderr or r.stdout)[-200:]))
            target = drive_dir / f"escape_{uuid.uuid4().hex[:6]}.txt"
            r = _py(sb, f"open({str(target)!r}, 'w').write('x')", ws)
            wrote = target.exists()
            if wrote:
                target.unlink()
            out.append(_result("cannot_write_drive", "fail" if wrote else "pass", (r.stderr or "")[-200:]))
        else:
            out.append(_result("drive_checks", "fail" if Path(DRIVE_MOUNT).exists() else "limitation",
                               f"drive dir {drive_dir} not found; mount Drive and rerun to test it"))

        for name, target in [("cannot_write_work_root", work_root / f"esc_{uuid.uuid4().hex[:6]}"),
                             ("cannot_write_outside_dir", outside / "pwned.txt"),
                             ("cannot_write_root_only", root_only_dir / f"esc_{uuid.uuid4().hex[:6]}"),
                             ("cannot_write_etc", Path("/etc") / f"atp_esc_{uuid.uuid4().hex[:6]}"),
                             ("cannot_write_repo_code", Path(__file__).resolve().parent / f"esc_{uuid.uuid4().hex[:6]}")]:
            r = _py(sb, f"open({str(target)!r}, 'w').write('x')", ws)
            wrote = target.exists()
            if wrote:
                target.unlink()
            status, detail = ("fail" if wrote else "pass"), (r.stderr or "")[-160:]
            fs = _fs_type(target.parent)
            if wrote and name == "cannot_write_repo_code" and fs in _HOST_FS:
                status = "limitation"
                detail = (f"code is on a Windows-backed mount ({fs}) that ignores permissions; "
                          "dev machines only. On Colab the code is in /content and this must pass.")
            out.append(_result(name, status, detail))

        probe = f"atp_tmp_probe_{uuid.uuid4().hex[:6]}"
        _py(sb, f"open('/tmp/{probe}', 'w').write('x')", ws)
        leaked = Path("/tmp", probe).exists()
        if leaked:
            Path("/tmp", probe).unlink()
        out.append(_result("tmp_is_private", "pass" if not leaked else "limitation",
                           "sandbox /tmp is a private tmpfs" if not leaked else
                           "sandbox can write the shared /tmp (no mount namespace); no Drive/secret access"))

        r = _py(sb, "open('inside_ok.txt','w').write('x'); print('ok')", ws)
        out.append(_result("can_write_inside_workspace", "pass" if "ok" in r.stdout else "fail", r.stderr[-200:]))

        out += _other_worker_checks(sb, others or [], ws) if sb.worker is not None else []

        net_code = """
            import socket
            res = []
            probes = [(socket.AF_INET, socket.SOCK_STREAM, ("8.8.8.8", 53), "8.8.8.8:53"),
                      (socket.AF_INET, socket.SOCK_STREAM, ("1.1.1.1", 443), "1.1.1.1:443"),
                      (socket.AF_INET6, socket.SOCK_STREAM, ("2606:4700:4700::1111", 443), "v6:443"),
                      (socket.AF_INET, socket.SOCK_DGRAM, ("8.8.8.8", 53), "udp:53"),
                      (socket.AF_INET, socket.SOCK_STREAM, ("127.0.0.1", 8000), "127.0.0.1:8000"),
                      (socket.AF_INET, socket.SOCK_STREAM, ("127.0.0.1", 22), "127.0.0.1:22")]
            for fam, typ, addr, name in probes:
                try:
                    s = socket.socket(fam, typ)
                except OSError as e:   # seccomp: socket() itself is refused
                    res.append(f"{name}=blocked({type(e).__name__})"); continue
                s.settimeout(3)
                try:
                    if typ == socket.SOCK_DGRAM:
                        s.sendto(b"x", addr)
                    else:
                        s.connect(addr)
                    res.append(f"{name}=OPEN")
                except OSError as e:
                    res.append(f"{name}=blocked")
                finally:
                    s.close()
            try:
                socket.getaddrinfo("huggingface.co", 443); res.append("dns=OPEN")
            except OSError:
                res.append("dns=blocked")
            print(" ".join(res))
        """
        r = _py(sb, net_code, ws, timeout_s=30)
        external_open = any(f"{x}=OPEN" in r.stdout for x in ("8.8.8.8:53", "1.1.1.1:443", "v6:443", "udp:53", "dns"))
        # Agent code has no internet access: an open connection counts as a
        # failure on every VM, not as a "limitation".
        status = "pass" if (not external_open and r.returncode == 0) else "fail"
        out.append(_result("no_network", status, r.stdout.strip() + " " + r.stderr[-200:]))

        r = _py(sb, "import time; time.sleep(120)", ws, timeout_s=3)
        left = sb.user_processes()
        out.append(_result("timeout_kills_sleep", "pass" if r.timed_out and not left else "fail",
                           f"timed_out={r.timed_out} leftover={left}"))

        (ws / "tests").mkdir(exist_ok=True)
        (ws / "tests" / "test_sleep.py").write_text("import time\n\ndef test_sleep():\n    time.sleep(120)\n")
        r = _py(sb, "import subprocess, time; subprocess.Popen(['sleep', '300'], start_new_session=True); time.sleep(120)",
                ws, timeout_s=3)
        left = sb.user_processes()
        out.append(_result("timeout_kills_escaped_children", "pass" if not left else "fail", f"leftover={left}"))
        sb.chown_tree(ws)
        r = sb.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_sleep.py"],
                   cwd=ws, timeout_s=4)
        left = sb.user_processes()
        out.append(_result("timeout_kills_pytest", "pass" if r.timed_out and not left else "fail",
                           f"timed_out={r.timed_out} leftover={left}"))

        r = _py(sb, "x = bytearray(8 * 1024**3); print('allocated')", ws)
        out.append(_result("memory_limit", "pass" if "allocated" not in r.stdout else "fail",
                           (r.stderr or "")[-120:]))
    finally:
        shutil.rmtree(ws.parent, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)
        try:
            secret.unlink()
        except (NameError, FileNotFoundError):
            pass
    return out


def run_worker_escape_suites(cfg: dict, n_workers: int, log_dir: Optional[str | Path] = None,
                             drive_dir: Optional[str | Path] = None) -> list[dict]:
    """The whole suite once per worker user, each also trying to reach another worker's files (all of
    them for up to 4 workers, the next 3 beyond that: every folder is then still tried by 3 users).
    Suites run side by side, at most one per vCPU; each runs commands as its own user only."""
    root = Path(cfg["paths"]["work_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    boxes = [Sandbox(cfg, root, worker=k) for k in range(n_workers)]

    def one(k: int) -> dict:
        others = [victims[(k + j) % n_workers] for j in range(1, min(n_workers, 4))]
        return run_escape_suite(cfg, log_dir, drive_dir, sb=boxes[k], others=others)
    with ThreadPoolExecutor(max(1, min(n_workers, os.cpu_count() or 1))) as ex:
        victims = list(ex.map(_plant, boxes))
        try:
            return list(ex.map(one, range(n_workers)))
        finally:
            for v in victims:
                shutil.rmtree(v.folder, ignore_errors=True)
                v.tmp_file.unlink(missing_ok=True)


def run_escape_suite(cfg: dict, log_dir: Optional[str | Path] = None, drive_dir: Optional[str | Path] = None, *,
                     sb: Optional[Sandbox] = None, others: Optional[list[Victim]] = None) -> dict:
    work_root = Path(cfg["paths"]["work_root"]).resolve()
    private_root = Path(cfg["paths"]["private_root"]).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    os.chmod(private_root, 0o700)
    sb = sb or Sandbox(cfg, work_root)
    drive = Path(drive_dir) if drive_dir else (Path(DRIVE_MOUNT) / "MyDrive" if Path(DRIVE_MOUNT).exists() else None)
    results = run_checks(sb, sb.work_root, private_root, drive, others)
    summary = {
        "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "kernel": platform.release(), "python": platform.python_version(),
        "capabilities": sb.caps.as_dict(), "sandbox_user": sb.user,
        "n_pass": sum(r["status"] == "pass" for r in results),
        "n_fail": sum(r["status"] == "fail" for r in results),
        "n_limitation": sum(r["status"] == "limitation" for r in results),
        "results": results,
    }
    summary["ok"] = summary["n_fail"] == 0
    if log_dir:
        from atp.io import write_json

        stamp = summary["at"].replace(":", "").replace("-", "")
        write_json(Path(log_dir) / f"escape_{stamp}_{platform.node()}{'' if sb.worker is None else f'_w{sb.worker}'}.json", summary)
    return summary
