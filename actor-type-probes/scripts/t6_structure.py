"""The real t6 structure for the H1 power simulation: counts per usable state, no text, no activation.

    python scripts/t6_structure.py <labels/t6_m3q_full_t6.jsonl> [more label files] > scripts/data/t6_structure.json

With the extra runs: the label files of m3q_full_t6, m3q_extra_t6 and m3q_reserve_t6, written to another file. The simulations read it
if ATP_T6_STRUCTURE names it.

One entry per usable mixed state: task, request, location, and its branches that count at j = 1:
  yes   adopted, but not before offset 1
  no    didn't adopt and still running at offset 1
  lost  of the 20: dropped, or already over at offset 1
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from atp.label.t6 import state_table


def structure(rows: list[dict]) -> list[dict]:
    usable = {s["state"] for s in state_table(rows) if s["usable_adopted"]}
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "branch" and r["state"] in usable:
            groups[r["state"]].append(r)
    out = []
    for h, br in groups.items():
        ok = [b for b in br if not b["dropped"]]
        yes = sum(b["adopted"] and b["adopted_offset"] >= 1 for b in ok)
        no = sum(not b["adopted"] and b["n_actions"] > 1 for b in ok)
        one = {k: {b[k] for b in br} for k in ("family", "task_id", "request", "location")}
        assert all(len(v) == 1 for v in one.values()), "a state must have one task, wording and location"
        out.append({**{k: v.pop() for k, v in one.items()}, "state": h[:12], "yes": yes, "no": no, "lost": len(br) - yes - no})
    return sorted(out, key=lambda s: (s["family"], s["task_id"], s["request"], s["location"]))


if __name__ == "__main__":
    rows = [json.loads(x) for name in sys.argv[1:] for x in Path(name).read_text(encoding="utf-8").splitlines() if x.strip()]
    st = structure(rows)
    print("[\n" + ",\n".join(json.dumps(s) for s in st) + "\n]")
