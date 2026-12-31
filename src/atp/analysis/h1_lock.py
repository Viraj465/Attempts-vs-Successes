"""H1 reads real activations only when section 11 of the pre-registration records the locked probe, the final margin of (d) and the
read point of (a).

Two records have to agree, and the analysis has to use exactly these values:
  configs/full_run_ready.json   every entry of t6_activations_and_probes and of t6_probe_scoring is filled: the extra t6 runs are
                                finished, 20 of their branches were checked blind for label bugs, and the power and K = 60
                                simulations were rerun on the final counts, before any score
  plan/preregistration.md       a row of the section 11 table holds each of these marks once, with the value in place of <...>:
                                    **LOCKED detection probe: `<name>`**       **LOCKED margin of H1(d): `<number>`**
                                    **LOCKED read point of H1(a): `<j>`**
A mark that is struck through (~~...~~) doesn't count, so a later decision strikes the old one. Anything unclear is a refusal.
"""
from __future__ import annotations

import re
from pathlib import Path

from atp.analysis.branching_sim import PROBE_LIST
from atp.analysis.read_point import READ_POINTS
from atp.config import REPO_ROOT
from atp.full_run import READY_FILE, not_ready

PREREG = Path(REPO_ROOT).parent / "plan" / "preregistration.md"
MARKS = {"probe": r"\*\*LOCKED detection probe: `([^`<>]+)`\*\*", "margin": r"\*\*LOCKED margin of H1\(d\): `([^`<>]+)`\*\*",
         "read_point": r"\*\*LOCKED read point of H1\(a\): `([^`<>]+)`\*\*"}
WHAT = {"probe": "locked probe", "margin": "final margin of (d)", "read_point": "read point of (a)"}
STEPS = ("t6_activations_and_probes", "t6_probe_scoring")


class NotLocked(RuntimeError):
    pass


def section_11(path: Path = PREREG) -> str:
    """The rows of the amendments table, without anything struck through."""
    if not Path(path).is_file():
        raise NotLocked(f"the pre-registration isn't at {path}")
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"(?ms)^## 11\. Amendments\s*$(.*?)(?=^## |\Z)", text)
    if not m:
        raise NotLocked("the pre-registration has no section 11")
    return re.sub(r"~~.*?~~", "", "\n".join(ln for ln in m[1].splitlines() if ln.startswith("|")))


def recorded(path: Path = PREREG) -> dict:
    """{"probe", "margin", "read_point"} as section 11 records them; None for what it doesn't record."""
    rows, out = section_11(path), {}
    for name, mark in MARKS.items():
        found = re.findall(mark, rows)
        if len(found) > 1:
            raise NotLocked(f"section 11 records the {name} {len(found)} times; strike the old ones through")
        out[name] = found[0] if found else None
    if out["probe"] is not None and out["probe"] not in PROBE_LIST:
        raise NotLocked(f"section 11 records an unknown probe: {out['probe']}")
    if out["margin"] is not None:
        try:
            out["margin"] = float(out["margin"])
        except ValueError:
            raise NotLocked(f"section 11 records a margin that isn't a number: {out['margin']}") from None
        if not 0 < out["margin"] < 0.5:
            raise NotLocked(f"section 11 records an impossible margin: {out['margin']}")
    if out["read_point"] is not None:
        if out["read_point"] not in map(str, READ_POINTS):
            raise NotLocked(f"section 11 records an impossible read point: {out['read_point']}")
        out["read_point"] = int(out["read_point"])
    return out


def check_real(probe: str, margin: float | None = None, read_point: int | None = None, *, prereg: Path = PREREG, ready_file: Path = READY_FILE) -> dict:
    """Raise unless real activations may be analysed with this probe, at this read point (and with this margin, where one is used)."""
    have = recorded(prereg)
    missing = [f"the {WHAT[k]} in section 11" for k, v in have.items() if v is None]
    missing += [f"{k} in {Path(ready_file).name}" for step in STEPS for k in not_ready(step, ready_file)]
    if missing:
        raise NotLocked("H1 may not run on real activations yet. Missing: " + "; ".join(missing))
    if probe != have["probe"]:
        raise NotLocked(f"the locked probe is {have['probe']}, not {probe}")
    if margin is not None and margin != have["margin"]:
        raise NotLocked(f"the final margin of (d) is {have['margin']}, not {margin}")
    if read_point != have["read_point"]:
        raise NotLocked(f"H1(a) is read at j = {have['read_point']}, not {read_point}")
    return have
