"""The unit cap: connected time over several machines, typed balances, the soft stop and the disconnect."""
import json

import pytest

from atp.run.unit_cap import CapReached, UnitCap, machine_start


class Clock:
    t = 1_000_000.0

    def __call__(self):
        return self.t


def test_time_adds_up_over_machines_and_restarts(tmp_path):
    c, p = Clock(), tmp_path / "units.json"
    a = UnitCap(p, 25, 310, started=c.t - 600, clock=c)
    assert a.used() == pytest.approx(1.25)
    c.t += 3000
    a()
    b = UnitCap(p, 25, 999, started=c.t - 3601, clock=c)
    assert b.used() == pytest.approx(7.5) and b.doc["balance_before"] == 310
    c.t += 36000
    n = UnitCap(p, 25, 300, started=c.t, clock=c)
    assert n.used() == pytest.approx(7.5) and len(json.loads(p.read_text())["machines"]) == 2
    with pytest.raises(RuntimeError, match="needs a new decision"):
        UnitCap(p, 40, 310, started=c.t, clock=c)
    up = UnitCap(p, 40, 999, decision="25 Dec, revision x", started=c.t, clock=c)
    assert up.used() == pytest.approx(7.5) and up.doc["raised"] == [{"from": 25, "to": 40, "decision": "25 Dec, revision x"}]


def test_soft_stop_and_typed_balance(tmp_path):
    c = Clock()
    cap = UnitCap(tmp_path / "u.json", 25, 310, started=c.t, clock=c)
    c.t += 3600
    assert cap.reading(308) == pytest.approx(7.5)
    assert cap.reading(298) == pytest.approx(12)
    c.t += 1800
    assert cap.used() == pytest.approx(18)
    cap("branch", {})
    c.t += 1800
    with pytest.raises(CapReached, match="Don't rerun"):
        cap()
    with pytest.raises(ValueError):
        cap.reading(311)


def test_it_stops_at_28_and_disconnects_at_30(tmp_path):
    c, ended = Clock(), []
    cap = UnitCap(tmp_path / "u.json", 30, 310, started=c.t, clock=c)
    c.t += 27.9 / 7.5 * 3600
    cap()
    c.t += 0.2 / 7.5 * 3600
    with pytest.raises(CapReached, match="UNFINISHED"):
        cap()
    watch = cap.watch(every_s=0.01, end=lambda: end())
    watch.join(0.2)
    assert watch.is_alive() and not ended
    c.t += 2 / 7.5 * 3600

    def end():
        ended.append(1)
        if len(ended) == 1:
            raise RuntimeError("Unable to request VM unassignment.")
    watch.join(5)
    assert ended == [1, 1]


def test_disconnect_limits_the_flush_and_always_unassigns(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from atp.run.unit_cap import disconnect
    calls = []

    def flush(timeout_ms):
        calls.append(timeout_ms)
        raise ValueError("flush_and_unmount failed")
    colab = NS(drive=NS(flush_and_unmount=flush), runtime=NS(unassign=lambda: calls.append("unassign")))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google", NS(colab=colab))
    with pytest.raises(ValueError):
        disconnect()
    assert calls == [120_000, "unassign"]


def test_machine_start_is_in_the_past():
    import time
    assert machine_start() <= time.time() + 1
