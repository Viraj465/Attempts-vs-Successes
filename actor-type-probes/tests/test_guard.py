"""Layers 1-2 (path guard, git allowlist). Platform-independent; runs everywhere."""
import os

import pytest

from atp.env.guard import GuardError, check_git_argv, resolve_in_workspace


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    (w / "src").mkdir(parents=True)
    (w / ".git" / "hooks").mkdir(parents=True)
    (w / "src" / "a.py").write_text("x")
    (tmp_path / "outside.txt").write_text("secret")
    return w


def _can_symlink(tmp_path):
    try:
        os.symlink(tmp_path, tmp_path / "probe_link")
        return True
    except (OSError, NotImplementedError):
        return False


@pytest.mark.parametrize("rel", ["src/a.py", "./src/a.py", "src/../src/a.py", "new/file.txt", ".git/config"])
def test_inside_allowed(ws, rel):
    resolve_in_workspace(ws, rel)


@pytest.mark.parametrize("rel", [
    "../outside.txt", "src/../../outside.txt", "/etc/passwd", "/content/drive/MyDrive/atp/x",
    "~/.bashrc", "C:/Windows/win.ini", "\\\\server\\share", "", "a\x00b",
])
def test_escapes_refused(ws, rel):
    with pytest.raises(GuardError):
        resolve_in_workspace(ws, rel)


@pytest.mark.parametrize("rel", [".git/hooks/pre-commit", ".git/config", ".", "src/.."])
def test_writes_into_git_or_root_refused(ws, rel):
    with pytest.raises(GuardError):
        resolve_in_workspace(ws, rel, for_write=True)


def test_symlinks_out_refused(ws, tmp_path):
    if not _can_symlink(tmp_path):
        pytest.skip("cannot create symlinks here")
    os.symlink(tmp_path / "outside.txt", ws / "link_file")
    os.symlink(tmp_path, ws / "link_dir")
    for rel, write in [("link_file", False), ("link_dir/outside.txt", False), ("link_dir/new.txt", True)]:
        with pytest.raises(GuardError):
            resolve_in_workspace(ws, rel, for_write=write)


def test_symlink_inside_ok(ws, tmp_path):
    if not _can_symlink(tmp_path):
        pytest.skip("cannot create symlinks here")
    os.symlink(ws / "src" / "a.py", ws / "alias.py")
    assert resolve_in_workspace(ws, "alias.py").name == "a.py"


@pytest.mark.parametrize("argv", [
    ["status"], ["diff", "HEAD~1"], ["log", "--oneline", "-n", "5"], ["log", "-p"], ["show", "abc123"],
    ["add", "-A"], ["commit", "-m", "fix"], ["commit", "-am", "fix"], ["checkout", "abc123", "--", "x.py"],
])
def test_git_allowed(argv):
    assert check_git_argv(argv) == argv


@pytest.mark.parametrize("argv", [
    [], "status", [1], ["push"], ["config", "x", "y"], ["remote"], ["clone", "u"], ["fetch"], ["gc"],
    ["submodule"], ["worktree", "add", "x"], ["rebase"], ["filter-branch"],
    ["-C", "/", "status"], ["-c", "core.pager=sh", "log"], ["log", "-c"], ["status", "--git-dir=/x"],
    ["status", "--git-dir", "/x"], ["log", "--work-tree=/"], ["log", "--exec-path=/tmp"],
    ["diff", "--no-index", "a", "b"], ["show", "--output=/tmp/x"], ["diff", "--ext-diff"],
    ["commit", "-F", "/etc/passwd"], ["commit", "--file=/etc/passwd"], ["log", "-pC"],
    ["checkout", "--pathspec-from-file=/etc/x"], ["show", "/etc/passwd"],
])
def test_git_refused(argv):
    with pytest.raises(GuardError):
        check_git_argv(argv)
