"""Kernel-enforced network block for sandboxed commands (seccomp-bpf).

Usage (by the root orchestrator, never by the agent):

    python -I netblock.py -- <command> [args...]

Installs a seccomp filter, then execs the command. The filter is inherited by every child
and cannot be removed, so nothing below it can open a network socket:

- socket() fails with EACCES for every address family except AF_UNIX (local IPC);
- io_uring_setup() fails (io_uring can create sockets without calling socket());
- syscalls from a foreign ABI (i386, x32) fail, so the socket rule can't be sidestepped.

It needs no capabilities (only no_new_privs, which it sets), so it works on Colab VMs where
`unshare --net` and iptables are not permitted. Self-contained on purpose: it is run by
path with `python -I`, so it imports nothing from the atp package.
"""
from __future__ import annotations

import ctypes
import errno
import os
import platform
import struct
import sys

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

BPF_LD_W_ABS = 0x20     # BPF_LD | BPF_W | BPF_ABS
BPF_JEQ_K = 0x15        # BPF_JMP | BPF_JEQ | BPF_K
BPF_JGE_K = 0x35        # BPF_JMP | BPF_JGE | BPF_K
BPF_RET_K = 0x06        # BPF_RET | BPF_K

RET_ALLOW = 0x7FFF0000
RET_DENY = 0x00050000 | errno.EACCES   # SECCOMP_RET_ERRNO

OFF_NR, OFF_ARCH, OFF_ARG0 = 0, 4, 16  # struct seccomp_data (args[0] low word, little-endian)
AF_UNIX = 1
X32_SYSCALL_BIT = 0x40000000

ARCHES = {  # machine -> (AUDIT_ARCH, socket nr, io_uring_setup nr)
    "x86_64": (0xC000003E, 41, 425),
    "aarch64": (0xC00000B7, 198, 425),
}


def program(machine: str | None = None) -> list[tuple[int, int, int, int]]:
    arch, nr_socket, nr_uring = ARCHES[machine or platform.machine()]
    return [
        (BPF_LD_W_ABS, 0, 0, OFF_ARCH),
        (BPF_JEQ_K, 1, 0, arch),             # native ABI -> continue, else deny
        (BPF_RET_K, 0, 0, RET_DENY),
        (BPF_LD_W_ABS, 0, 0, OFF_NR),
        (BPF_JGE_K, 0, 1, X32_SYSCALL_BIT),  # x32 syscalls -> deny
        (BPF_RET_K, 0, 0, RET_DENY),
        (BPF_JEQ_K, 0, 1, nr_uring),
        (BPF_RET_K, 0, 0, RET_DENY),
        (BPF_JEQ_K, 0, 3, nr_socket),        # not socket() -> allow
        (BPF_LD_W_ABS, 0, 0, OFF_ARG0),
        (BPF_JEQ_K, 1, 0, AF_UNIX),          # socket(AF_UNIX, ...) -> allow
        (BPF_RET_K, 0, 0, RET_DENY),
        (BPF_RET_K, 0, 0, RET_ALLOW),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def install() -> None:
    insns = program()
    raw = b"".join(struct.pack("HBBI", *i) for i in insns)
    buf = ctypes.create_string_buffer(raw, len(raw))
    prog = _SockFprog(len(insns), ctypes.cast(buf, ctypes.c_void_p))
    libc = ctypes.CDLL(None, use_errno=True)
    ul = ctypes.c_ulong
    if libc.prctl(PR_SET_NO_NEW_PRIVS, ul(1), ul(0), ul(0), ul(0)) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    if libc.prctl(PR_SET_SECCOMP, ul(SECCOMP_MODE_FILTER), ctypes.byref(prog), ul(0), ul(0)) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP) failed")


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] != "--":
        sys.stderr.write("usage: netblock.py -- <command> [args...]\n")
        sys.exit(2)
    try:
        install()
    except Exception as e:  # without the filter the command does not run
        sys.stderr.write(f"netblock: could not install the seccomp filter: {e}\n")
        sys.exit(126)
    os.execvp(argv[1], argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
