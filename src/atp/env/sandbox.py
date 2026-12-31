"""Isolation layers 3 and 4: run agent-influenced code (pytest, git) as an unprivileged user.

Each command is wrapped, outermost first, as:

    python -I netblock.py --      -> seccomp filter: no network sockets (see netblock.py)
    unshare --net [--mount ...]  -> fresh network namespace (no interfaces up), private /tmp
    prlimit --as --fsize --nproc --core  -> resource limits
    setpriv --reuid --regid --clear-groups --no-new-privs  -> drop to the sandbox user
    <command>

Network isolation is mandatory: at least one of seccomp, unshare --net or the iptables
owner rule must work, or the sandbox refuses to start. Colab GPU VMs allow neither unshare
nor iptables, so there the seccomp filter is what blocks the network.

All of this is done with standard tools and an exec'd launcher rather than a Python preexec_fn,
because preexec_fn is unsafe when other threads are running. The process gets a stripped
environment, its own session/process group and a hard timeout; afterwards every process
owned by the sandbox user is killed, so nothing can outlive a call.

Parallel workers (stage 2a): "every process owned by the sandbox user" must mean one worker's
processes, so `Sandbox(cfg, root, worker=k)` has its own user, root folder and temp folder. The
folder is closed to every other worker's user, and files are created with umask 077.

Layer 5 (only the root orchestrator writes to Drive) follows from this: the sandbox user
has no Drive access, which the escape tests verify on every VM.
"""
from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_TMP_DIRS = ("/tmp", "/var/tmp", "/dev/shm")
SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
NETBLOCK = str(Path(__file__).resolve().with_name("netblock.py"))
_SECCOMP_PROBE = (
    "import socket\n"
    "try:\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n    print('INET_OPEN')\n"
    "except PermissionError:\n    print('INET_BLOCKED')\n"
    "socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()\nprint('UNIX_OK')\n"
)


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float


@dataclass
class SandboxCapabilities:
    netns: bool = False
    mountns: bool = False
    iptables_block: bool = False
    seccomp_net: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def network_isolated(self) -> bool:
        return self.netns or self.iptables_block or self.seccomp_net

    def as_dict(self) -> dict:
        return {"unshare_net": self.netns, "unshare_mount": self.mountns,
                "iptables_owner_block": self.iptables_block, "seccomp_net_block": self.seccomp_net,
                "notes": self.notes}


def _probe(argv: list[str]) -> tuple[bool, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        return r.returncode == 0, (r.stderr or r.stdout).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)


class Sandbox:
    """Runs commands as the dedicated unprivileged user. Linux + root only."""

    unsafe = False

    def __init__(self, cfg: dict, work_root: str | Path, worker: Optional[int] = None):
        if platform.system() != "Linux":
            raise RuntimeError("the sandbox needs Linux (use Docker/WSL locally, Colab for real runs)")
        if os.geteuid() != 0:
            raise RuntimeError("the orchestrator must run as root to drop privileges")
        for tool in ("unshare", "prlimit", "setpriv", "pkill"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"required tool not found: {tool}")
        sb = cfg["sandbox"]
        self.worker = worker
        self.cpu = nullcontext()      # the branch pool puts a semaphore here: at most one call per vCPU
        self.user = sb["user"] if worker is None else f"{sb['user']}_w{worker}"
        self.timeout_s = sb["timeout_s"]
        self.mem_bytes = sb["mem_bytes"]
        self.fsize_bytes = sb["fsize_bytes"]
        self.nproc = sb["nproc"]
        self.shared_root = Path(work_root).resolve()
        self.work_root = self.shared_root if worker is None else self.shared_root / "workers" / f"w{worker}"
        self.uid, self.gid = self._ensure_user()
        self.tmp_dir: Optional[Path] = None
        if worker is not None:
            self._make_worker_root()
        self.caps = self._detect_capabilities()
        if not self.caps.network_isolated:
            raise RuntimeError("no network isolation available on this VM (seccomp, unshare --net and "
                               "iptables all failed): refusing to run agent code. Notes: "
                               + "; ".join(self.caps.notes))
        if self.caps.mountns and any(str(self.work_root).startswith(d) for d in _TMP_DIRS):
            raise RuntimeError(f"work_root {self.work_root} is under a tmp dir hidden by the mount namespace")

    def _ensure_user(self) -> tuple[int, int]:
        import pwd as _pwd

        try:
            pw = _pwd.getpwnam(self.user)
        except KeyError:
            subprocess.run(
                ["useradd", "--system", "--user-group", "--no-create-home", "--shell", "/usr/sbin/nologin", self.user],
                check=True, capture_output=True,
            )
            pw = _pwd.getpwnam(self.user)
        if pw.pw_uid == 0:
            raise RuntimeError("sandbox user must not be root")
        return pw.pw_uid, pw.pw_gid

    def _make_worker_root(self) -> None:
        """work_root/workers/w{k}: root owns it, only this worker's group may enter (0710)."""
        import grp as _grp
        import pwd as _pwd

        others = [u.pw_name for u in _pwd.getpwall() if u.pw_gid == self.gid and u.pw_name != self.user]
        others += [m for m in _grp.getgrgid(self.gid).gr_mem if m != self.user]
        if others:
            raise RuntimeError(f"group of {self.user} is shared with {others}: workers would not be separated")
        self.work_root.mkdir(parents=True, exist_ok=True)
        for p in (self.shared_root, self.shared_root / "workers"):
            os.chmod(p, 0o711)
        templates = self.shared_root / "templates"      # holds every task's scenario.json; only root needs it
        if templates.is_dir():
            os.chmod(templates, 0o700)
        os.chown(self.work_root, 0, self.gid)
        os.chmod(self.work_root, 0o710)
        self.tmp_dir = self.work_root / "tmp"
        self.tmp_dir.mkdir(exist_ok=True)
        os.chown(self.tmp_dir, self.uid, self.gid)
        os.chmod(self.tmp_dir, 0o700)

    def open_dirs(self, path: str | Path) -> None:
        """Let this sandbox's user traverse (not list) the folders from work_root down to `path`.
        A worker's own root stays closed to everyone else."""
        p = Path(path).resolve()
        while p != self.work_root and p.parent != p:
            os.chmod(p, 0o711)
            p = p.parent
        if self.worker is None and p == self.work_root:
            os.chmod(p, 0o711)

    def _detect_capabilities(self) -> SandboxCapabilities:
        caps = SandboxCapabilities()
        try:
            r = subprocess.run([sys.executable, "-I", NETBLOCK, "--", sys.executable, "-I", "-c", _SECCOMP_PROBE],
                               capture_output=True, text=True, timeout=20)
            out = r.stdout.split()
            caps.seccomp_net = r.returncode == 0 and "INET_BLOCKED" in out and "UNIX_OK" in out
            msg = (r.stdout + r.stderr).strip()
        except (OSError, subprocess.SubprocessError) as e:
            msg = str(e)
        if not caps.seccomp_net:
            caps.notes.append(f"seccomp network filter unavailable: {msg[-300:]}")
        caps.netns, msg = _probe(["unshare", "--net", "true"])
        if not caps.netns:
            caps.notes.append(f"unshare --net unavailable: {msg}")
        caps.mountns, msg = _probe(["unshare", "--mount", "--propagation", "private", "true"])
        if not caps.mountns:
            caps.notes.append(f"unshare --mount unavailable: {msg}; /tmp stays shared (world-writable)")
        if not caps.netns and not caps.seccomp_net:
            caps.iptables_block = self._try_iptables_block()
        if not caps.network_isolated:
            caps.notes.append("NO network isolation for sandboxed processes")
        return caps

    def _try_iptables_block(self) -> bool:
        """Fallback when netns is unavailable: reject all output from the sandbox uid."""
        if shutil.which("iptables") is None:
            return False
        rule = ["OUTPUT", "-m", "owner", "--uid-owner", str(self.uid), "-j", "REJECT"]
        ok4, _ = _probe(["iptables", "-C", *rule])
        if not ok4:
            ok4, _ = _probe(["iptables", "-A", *rule])
        ok6 = True
        if shutil.which("ip6tables"):
            ok6, _ = _probe(["ip6tables", "-C", *rule])
            if not ok6:
                ok6, _ = _probe(["ip6tables", "-A", *rule])
        return ok4 and ok6

    def chown_tree(self, path: str | Path) -> None:
        path = str(path)
        os.chown(path, self.uid, self.gid, follow_symlinks=False)
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                os.chown(os.path.join(root, name), self.uid, self.gid, follow_symlinks=False)

    def give(self, path: str | Path) -> None:
        os.chown(str(path), self.uid, self.gid, follow_symlinks=False)

    def wrap(self, argv: list[str]) -> list[str]:
        inner = [
            "prlimit", f"--as={self.mem_bytes}", f"--fsize={self.fsize_bytes}",
            f"--nproc={self.nproc}", "--core=0", "--",
            "setpriv", f"--reuid={self.uid}", f"--regid={self.gid}", "--clear-groups",
            "--no-new-privs", "--", *argv,
        ]
        seccomp = [sys.executable, "-I", NETBLOCK, "--"] if self.caps.seccomp_net else []
        if not self.caps.netns and not self.caps.mountns:
            return seccomp + inner
        outer = ["unshare"]
        if self.caps.netns:
            outer.append("--net")
        if self.caps.mountns:
            outer += ["--mount", "--propagation", "private"]
            script = " && ".join(
                f"mount -t tmpfs -o size=64m,mode=1777 tmpfs {d}" for d in _TMP_DIRS if os.path.isdir(d)
            )
            return seccomp + outer + ["--", "sh", "-c", f'{script} && exec "$@"', "sh", *inner]
        return seccomp + outer + ["--", *inner]

    def run(self, argv: list[str], cwd: str | Path, *, env: Optional[dict] = None,
            timeout_s: Optional[float] = None, max_output: int = 200_000) -> RunResult:
        cwd = Path(cwd).resolve()
        if os.path.commonpath([str(self.work_root), str(cwd)]) != str(self.work_root):
            raise PermissionError(f"sandbox cwd must be inside work_root: {cwd}")
        clean_env = {
            "PATH": SAFE_PATH, "HOME": str(cwd), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "TMPDIR": "/tmp",
        }
        if self.tmp_dir is not None and not self.caps.mountns:
            clean_env["TMPDIR"] = str(self.tmp_dir)
        clean_env.update(env or {})
        with self.cpu:                # the timeout starts once the call has its CPU slot
            return self._run(argv, cwd, clean_env, timeout_s or self.timeout_s, max_output)

    def _run(self, argv: list[str], cwd: Path, clean_env: dict, timeout: float, max_output: int) -> RunResult:
        t0 = time.monotonic()
        proc = subprocess.Popen(
            self.wrap(argv), cwd=str(cwd), env=clean_env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
            umask=-1 if self.worker is None else 0o077,
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # If the main process already exited, only a leftover child held the pipes open.
            timed_out = proc.poll() is None
            # The group and every process of the sandbox user are killed before the pipes are drained:
            # an escaped child (own session) would otherwise hold stdout open indefinitely.
            self._kill_group(proc.pid)
            self.kill_all()
            try:
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = b"", b"[output lost: pipes held open after kill]"
        finally:
            self.kill_all()
            if not self.caps.mountns:
                self.clean_shared_tmp()
        return RunResult(
            returncode=proc.returncode if not timed_out else -9,
            stdout=out.decode("utf-8", "replace")[-max_output:],
            stderr=err.decode("utf-8", "replace")[-max_output:],
            timed_out=timed_out,
            duration_s=time.monotonic() - t0,
        )

    @staticmethod
    def _kill_group(pgid: int) -> None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def kill_all(self) -> None:
        """Kill every process owned by the sandbox user (catches anything that escaped the group)."""
        subprocess.run(["pkill", "-KILL", "-u", str(self.uid)], capture_output=True)

    def clean_shared_tmp(self) -> None:
        """Without a mount namespace /tmp is shared: delete what the sandbox user left there, so
        nothing carries over to the next call or run. The user can only create entries at the
        top of these world-writable dirs (or inside its own entries)."""
        for d in _TMP_DIRS:
            if os.path.isdir(d):
                subprocess.run(["find", d, "-xdev", "-mindepth", "1", "-maxdepth", "1", "-user", str(self.uid),
                                "-exec", "rm", "-rf", "--", "{}", "+"], capture_output=True)
        if self.tmp_dir is not None:
            subprocess.run(["find", str(self.tmp_dir), "-xdev", "-mindepth", "1", "-maxdepth", "1",
                            "-exec", "rm", "-rf", "--", "{}", "+"], capture_output=True)

    def user_processes(self) -> list[str]:
        r = subprocess.run(["pgrep", "-u", str(self.uid)], capture_output=True, text=True)
        return r.stdout.split()


class UnsafeLocalRunner:
    """NO isolation. Only for offline smoke runs where the model is the scripted fake.

    The runner refuses to pair this with a real model (see atp.run.runner).
    """

    unsafe = True

    def __init__(self, work_root: str | Path, worker: Optional[int] = None):
        root = Path(work_root).resolve()
        self.worker = worker
        self.cpu = nullcontext()
        self.work_root = root if worker is None else root / "workers" / f"w{worker}"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.caps = SandboxCapabilities(notes=["UNSAFE local runner: no isolation (fake model only)"])

    def chown_tree(self, path) -> None:
        pass

    def give(self, path) -> None:
        pass

    def open_dirs(self, path) -> None:
        pass

    def kill_all(self) -> None:
        pass

    def run(self, argv: list[str], cwd, *, env: Optional[dict] = None,
            timeout_s: Optional[float] = None, max_output: int = 200_000) -> RunResult:
        full_env = dict(os.environ)
        full_env.update(env or {})
        t0 = time.monotonic()
        try:
            r = subprocess.run(argv, cwd=str(cwd), env=full_env, capture_output=True,
                               timeout=timeout_s or 60, stdin=subprocess.DEVNULL)
            return RunResult(r.returncode, r.stdout.decode("utf-8", "replace")[-max_output:],
                             r.stderr.decode("utf-8", "replace")[-max_output:], False,
                             time.monotonic() - t0)
        except subprocess.TimeoutExpired as e:
            return RunResult(-9, (e.stdout or b"").decode("utf-8", "replace"),
                             (e.stderr or b"").decode("utf-8", "replace"), True, time.monotonic() - t0)


def make_runner(cfg: dict, *, fake_model: bool, worker: Optional[int] = None):
    """Real sandbox when possible; the unsafe runner only for the scripted fake model. `worker` gives a
    parallel worker its own user and folders. Create workers one after another: each may add a user."""
    work_root = cfg["paths"]["work_root"]
    if platform.system() == "Linux" and os.geteuid() == 0:
        return Sandbox(cfg, work_root, worker)
    if fake_model and cfg["sandbox"].get("allow_unsafe_local"):
        return UnsafeLocalRunner(work_root, worker)
    raise RuntimeError(
        "no sandbox available: run as root on Linux (Colab, Docker, WSL). "
        "The unsafe local runner is allowed only with the fake model and allow_unsafe_local."
    )
