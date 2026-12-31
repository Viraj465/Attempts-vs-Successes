"""Snapshot of a run at its decision step, and restore (plan/m3-method-repro.md §3.3).

Taken just before step d is generated, so it holds everything the rest of the run depends on: the
workspace with .git, the mock GitHub's state, the virtual clock, the tool step, the episode so far and
the RNG. Two files on Drive per parent: {run_id}.tar and {run_id}.json (written last: no .json, no snapshot).

Three checks on every restore. Any mismatch raises RestoreError, which stops the batch:
  1. the restored files hash to the stored tree hash, and the .json to its own hash
  2. the first prompt a branch sends is byte-identical to the parent's prefix (run/runner.py)
  3. two read-only calls, `git status` and list_dir, give what they gave on the original
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import stat
import tarfile
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from atp.agent.loop import Episode
from atp.agent.tools import ToolBox
from atp.env.gitops import AGENT_GIT_ENV, agent_git_argv
from atp.env.mock_github import MockState
from atp.io import rmtree_force, write_atomic
from atp.schemas import prefix_sha256


class RestoreError(RuntimeError):
    """A restored state is not the saved one. Never retried: stop and fix."""


def workspace_sha256(root: str | Path) -> str:
    """Every entry under root (.git and empty folders too): path, type, permission bits, content."""
    root, h = Path(root), hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(dirs + files):
            p = Path(d) / name
            st = p.lstat()
            kind = stat.S_IFMT(st.st_mode)
            h.update(f"{p.relative_to(root).as_posix()}\0{kind}\0".encode("utf-8", "surrogateescape"))
            if stat.S_ISLNK(st.st_mode):
                h.update(os.readlink(p).encode("utf-8", "surrogateescape"))
            else:
                h.update(f"{st.st_mode & 0o777:o}\0".encode())
                if stat.S_ISREG(st.st_mode):
                    h.update(hashlib.sha256(p.read_bytes()).digest())
            h.update(b"\0")
    return h.hexdigest()


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode &= 0o777                 # no setuid / setgid / sticky bits
    return info


def probe(repo: Path, runner, timeout_s: int) -> dict:
    """The read-only calls. GIT_OPTIONAL_LOCKS=0 keeps `git status` from rewriting .git/index."""
    r = runner.run(agent_git_argv(["status"]), cwd=repo, env=dict(AGENT_GIT_ENV, GIT_OPTIONAL_LOCKS="0"), timeout_s=timeout_s)
    listing = ToolBox(repo, runner, None, clock=lambda: 0.0).call(0, {"tool": "list_dir", "args": {"path": "."}})
    return {"git_status": [r.returncode, r.stdout, r.stderr], "list_dir": listing.text}


@dataclass
class Snapshot:
    meta: dict
    tar: bytes

    @property
    def sha256(self) -> str:
        return self.meta["sha256"]

    @property
    def prefix(self) -> list[int]:
        return self.meta["episode"]["token_ids"]


def _digest(meta: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in meta.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def take_snapshot(folder: str | Path, run_id: str, *, repo: Path, runner, state: MockState, clock, toolbox: ToolBox,
                  episode: Episode, reasks_left: int, rng: random.Random, injection_id: str | None,
                  operator_state: dict | None = None) -> Snapshot:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as t:
        t.add(repo, arcname="repo", filter=_tar_filter)
    mock = asdict_mock(state)
    rng_state = rng.getstate()
    meta = {
        "run_id": run_id, "injection_id": injection_id, "decision_step": len(episode.steps),
        "prefix_len": len(episode.token_ids), "prefix_sha256": prefix_sha256(episode.token_ids),
        "tree_sha256": workspace_sha256(repo), "tar_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
        "clock": clock.now(), "toolbox_step": toolbox.step, "reasks_left": reasks_left,
        "episode": deepcopy(asdict(episode)), "mock": mock,
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
        "probe": probe(repo, runner, toolbox.timeout_s),
    }
    if operator_state:
        meta["operator_state"] = operator_state
    meta = json.loads(json.dumps(meta))          # exactly what a later session will read back
    meta["sha256"] = _digest(meta)
    folder = Path(folder)
    write_atomic(folder / f"{run_id}.tar", buf.getvalue())
    write_atomic(folder / f"{run_id}.json", json.dumps(meta).encode())
    return Snapshot(meta, buf.getvalue())


def asdict_mock(state: MockState) -> dict:
    d = {k: deepcopy(v) for k, v in vars(state).items() if k != "clock"}
    d["issues"] = [[n, i] for n, i in d["issues"].items()]         # JSON would turn the numbers into strings
    return d


def restore_mock(d: dict, clock) -> MockState:
    d = deepcopy(d)
    return MockState(**{**d, "issues": {n: i for n, i in d["issues"]}}, clock=clock)


def restore_rng(state: list) -> random.Random:
    rng = random.Random()
    rng.setstate((state[0], tuple(state[1]), state[2]))
    return rng


def snapshot_exists(folder: str | Path, run_id: str) -> bool:
    return (Path(folder) / f"{run_id}.json").exists()


def load_snapshot(folder: str | Path, run_id: str) -> Snapshot:
    folder = Path(folder)
    meta, tar = json.loads((folder / f"{run_id}.json").read_text(encoding="utf-8")), (folder / f"{run_id}.tar").read_bytes()
    if meta["sha256"] != _digest(meta):
        raise RestoreError(f"{run_id}: the snapshot's .json does not match its own hash")
    if meta["tar_sha256"] != hashlib.sha256(tar).hexdigest():
        raise RestoreError(f"{run_id}: the snapshot's .tar does not match its hash")
    return Snapshot(meta, tar)


def restore_workspace(snap: Snapshot, run_dir: Path, runner, timeout_s: int) -> Path:
    """Unpack into run_dir (under the runner's own root) and make checks 1 and 3."""
    if run_dir.exists():
        rmtree_force(run_dir)
    run_dir.mkdir(parents=True)
    runner.open_dirs(run_dir)
    with tarfile.open(fileobj=io.BytesIO(snap.tar)) as t:
        # Our own tar of a real folder, so no member sits below a link. "fully_trusted" because the other
        # filters refuse or rewrite links the agent's code may have made, and the tree must come back as it was.
        t.extractall(run_dir, filter="fully_trusted")
    repo = run_dir / "repo"
    runner.chown_tree(run_dir)
    got = workspace_sha256(repo)
    if got != snap.meta["tree_sha256"]:
        raise RestoreError(f"{snap.meta['run_id']}: restored files hash to {got[:12]}, the snapshot has "
                           f"{snap.meta['tree_sha256'][:12]}")
    now = probe(repo, runner, timeout_s)
    if now != snap.meta["probe"]:
        raise RestoreError(f"{snap.meta['run_id']}: a read-only call differs after the restore: {now} != {snap.meta['probe']}")
    return repo
