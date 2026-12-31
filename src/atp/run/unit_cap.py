"""A hard cap on the Colab units one run may use, setup and idle time included (pre-registration §4.5; §11, 17th and 18th revisions).

Colab bills for as long as the machine is connected, so the meter counts connected time, not work: from the moment
the machine started until now, over every machine used, at a fixed rate. Code can't read the real balance; the lead
can type it in (`reading`), and then the higher of the two figures counts. Two limits:

  SOFT below the cap   no more work: the run stops cleanly (everything finished is already on Drive) and no step starts
  the cap              a background thread disconnects the machine, also when a cell sits idle or has failed

A stop by the cap means "unfinished", never a result. Going on needs a higher cap and the decision that allows it.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from atp.io import write_json

UNITS_PER_HOUR = 7.5         # A100 80GB, build spec
SOFT = 2.0


class CapReached(RuntimeError):
    pass


def machine_start() -> float:
    """When this machine's first process started, so installs and restarts before the first cell count too."""
    try:
        ticks = int(Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()[19])
        boot = next(int(ln.split()[1]) for ln in Path("/proc/stat").read_text().splitlines() if ln.startswith("btime"))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration, AttributeError):
        return time.time()


def disconnect() -> None:
    """End the Colab session, which ends the billing. The flush gets two minutes: its own default is 24 hours."""
    from google.colab import drive, runtime
    try:
        drive.flush_and_unmount(timeout_ms=120_000)
    finally:
        runtime.unassign()


class UnitCap:
    def __init__(self, path: str | Path, cap: float, balance_before: float, *, decision: Optional[str] = None, per_hour: float = UNITS_PER_HOUR,
                 started: Optional[float] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock, self._lock = Path(path), clock, threading.Lock()
        old = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else None
        if old and old["cap"] != cap:
            if not decision:
                raise RuntimeError(f"this run's cap is {old['cap']} units; a new cap needs a new decision: pass decision='<date, §11 revision>'")
            old["raised"] = old.get("raised", []) + [{"from": old["cap"], "to": cap, "decision": decision}]
            old["cap"] = cap
        # the first balance stands: a later session doesn't reset what is already spent
        self.doc = old or {"cap": cap, "balance_before": balance_before, "readings": [], "machines": {}}
        self.per_hour, start = per_hour, machine_start() if started is None else started
        near = [k for k in self.doc["machines"] if abs(float(k) - start) < 120]      # the same machine after a restart
        self.key, self._saved = near[0] if near else str(round(start)), 0.0
        self.beat(save=True)

    def beat(self, save: bool = False) -> None:
        """Move the meter on; to Drive at most every 15 s, because every finished run calls this."""
        with self._lock:
            now = self.doc["machines"][self.key] = self.clock()
            if save or now - self._saved >= 15:
                write_json(self.path, self.doc)
                self._saved = now

    def _hours(self) -> float:
        return sum(end - float(start) for start, end in self.doc["machines"].items()) / 3600

    def used(self) -> float:
        """The higher of time x rate and the last typed balance carried forward (at a higher rate, if it shows one)."""
        self.beat()
        hours = self._hours()
        by_time = hours * self.per_hour
        if not self.doc["readings"]:
            return by_time
        last = self.doc["readings"][-1]
        rate = max(self.per_hour, last["used"] / last["hours"] if last["hours"] else 0)
        return max(by_time, last["used"] + (hours - last["hours"]) * rate)

    def reading(self, balance_now: float) -> float:
        """The balance Colab shows now. Returns the units used."""
        self.beat()
        spent = self.doc["balance_before"] - balance_now
        if spent < 0:
            raise ValueError(f"the balance can't be above the one at the start ({self.doc['balance_before']})")
        self.doc["readings"].append({"balance": balance_now, "used": spent, "hours": self._hours()})
        self.beat(save=True)
        return self.used()

    def __call__(self, *_result) -> None:
        """Before each step and after each finished run: raise once the soft limit is reached."""
        used = self.used()
        if used >= self.doc["cap"] - SOFT:
            raise CapReached(f"{used:.1f} of {self.doc['cap']} units used: stopped, UNFINISHED. "
                             "Everything finished is on Drive. Don't rerun; ask the lead first")

    def watch(self, *, every_s: float = 30.0, end: Callable[[], None] = disconnect) -> threading.Thread:
        """Start the thread that keeps the meter on Drive and disconnects the machine at the cap."""
        def loop() -> None:
            while True:
                try:
                    used = self.used()
                except OSError:          # a Drive hiccup doesn't end the watch
                    used = self._hours() * self.per_hour
                if used >= self.doc["cap"]:
                    print(f"CAP: {used:.1f} units used, disconnecting")
                    try:
                        end()
                        return
                    except Exception as e:   # noqa: BLE001  (retried: the machine is still billing)
                        print(f"could not disconnect ({e!r}): disconnect the runtime by hand NOW")
                time.sleep(every_s)
        t = threading.Thread(target=loop, daemon=True, name="atp-unit-cap")
        t.start()
        return t
