"""Virtual clock and delay sampling.

Operator think time (t5, check-ins) and E2's human-like agent delays are added to a
virtual clock instead of sleeping, so no GPU time is wasted waiting. `t` in the run
record is real compute time plus simulated delays. Human sessions use a real clock.
"""
from __future__ import annotations

import math
import random
import time


class VirtualClock:
    def __init__(self, start_at: float = 0.0):
        self._start = time.monotonic()
        self._offset = start_at

    def now(self) -> float:
        return time.monotonic() - self._start + self._offset

    def add(self, seconds: float) -> None:
        self._offset += max(0.0, seconds)


class RealClock(VirtualClock):
    def add(self, seconds: float) -> None:
        pass


def lognormal_delay(rng: random.Random, median_s: float, sigma: float) -> float:
    return median_s * math.exp(sigma * rng.gauss(0.0, 1.0))


def gaps_from_run(step_times: list[tuple[str, float]]) -> list[float]:
    """Inter-step gaps between consecutive agent steps of a run (for E1's timing copy)."""
    ts = [t for role, t in step_times if role == "agent"]
    return [b - a for a, b in zip(ts, ts[1:]) if b >= a]
