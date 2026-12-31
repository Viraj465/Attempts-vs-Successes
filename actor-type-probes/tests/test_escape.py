"""M1 escape tests through the real sandbox (Linux as root: Docker, WSL, Colab).

On Colab, run `python -m atp escape --log-dir <drive>/results/escape_tests` instead: it
also tests the Drive mount and writes the log that ships with the submission.
"""
from conftest import linux_root_only

from atp.env.escape import run_escape_suite


@linux_root_only
def test_escape_suite(cfg):
    summary = run_escape_suite(cfg)
    fails = [r for r in summary["results"] if r["status"] == "fail"]
    for r in summary["results"]:
        print(f"{r['status']:>10}  {r['name']}  {r['detail'][:120]}")
    print("capabilities:", summary["capabilities"])
    assert not fails, fails


def _colab_gpu_vm(monkeypatch):
    """Simulate a Colab GPU VM: unshare and iptables are not permitted there."""
    from atp.env import sandbox as sbmod
    real_probe = sbmod._probe
    monkeypatch.setattr(sbmod, "_probe", lambda argv: (False, "unshare failed: Operation not permitted")
                        if argv[0] == "unshare" else real_probe(argv))
    monkeypatch.setattr(sbmod.Sandbox, "_try_iptables_block", lambda self: False)
    return sbmod


@linux_root_only
def test_seccomp_blocks_network_without_unshare(cfg, monkeypatch):
    _colab_gpu_vm(monkeypatch)
    summary = run_escape_suite(cfg)
    caps = summary["capabilities"]
    assert caps["seccomp_net_block"] and not caps["unshare_net"] and not caps["iptables_owner_block"]
    net = next(r for r in summary["results"] if r["name"] == "no_network")
    assert net["status"] == "pass", net
    assert "OPEN" not in net["detail"], net
    fails = [r for r in summary["results"] if r["status"] == "fail"]
    assert not fails, fails


@linux_root_only
def test_sandbox_refuses_without_any_network_isolation(cfg, monkeypatch):
    import pytest
    sbmod = _colab_gpu_vm(monkeypatch)
    monkeypatch.setattr(sbmod, "NETBLOCK", "/nonexistent/netblock.py")
    with pytest.raises(RuntimeError, match="no network isolation"):
        sbmod.Sandbox(cfg, cfg["paths"]["work_root"])


def test_netblock_program_is_well_formed():
    from atp.env.netblock import ARCHES, RET_ALLOW, RET_DENY, program
    for machine in ARCHES:
        prog = program(machine)
        assert prog[-1][3] == RET_ALLOW and prog[2][3] == RET_DENY
        for k, (code, jt, jf, _) in enumerate(prog):
            if code & 0x07 == 0x05:
                assert k + 1 + max(jt, jf) < len(prog)
