"""Blind check of 20 branches of the extra t6 runs (lead, 26 Dec 2026). It looks for bugs in the label rules on tasks they haven't
been checked on; it doesn't repeat the 50-item check, whose label is unchanged.

10 branches per family, 5 labelled adopted and 5 not, 4 of each 5 from reserve tasks where the family has other extra runs (B's
top-up), and from as many different tasks as possible. A group that runs short is filled inside its family.
More than 10% differing is a warning. Every difference is listed: a label bug stops the study before any scoring, and the lead decides.
"""
from __future__ import annotations

import json
import random
from collections import Counter

from atp.io import write_json
from atp.label import handcheck
from atp.label.labelcheck import MAX_DISAGREEMENT

NAME, PER_GROUP, RESERVE, SEED = "check20", 5, 4, 20261226


def _is_reserve(row: dict) -> bool:
    return row["run_id"].startswith("reserve-")


def _pick(rng: random.Random, pool: list[dict], n: int, tasks: Counter) -> list[dict]:
    """n rows of the pool, each time from a task used least so far."""
    pool, out = sorted(pool, key=lambda r: r["run_id"]), []
    rng.shuffle(pool)
    while pool and len(out) < n:
        r = min(pool, key=lambda r: tasks[r["task_id"]])
        pool.remove(r)
        tasks[r["task_id"]] += 1
        out.append(r)
    return out


def draw(cfg: dict, rows: list[dict]) -> int:
    """Draw the items once; a later call keeps them. `rows`: label rows of every extra run. The file holds no labels."""
    path, _ = handcheck._paths(cfg, NAME)
    if path.exists():
        return len(json.loads(path.read_text(encoding="utf-8"))["items"])
    valid = [r for r in rows if r["kind"] == "branch" and not r["dropped"]]
    if other := [r["run_id"] for r in valid if not r["run_id"].startswith(("reserve-", "topup-"))]:
        raise RuntimeError(f"only the extra runs are checked here, not {other[:3]}")
    rng, items = random.Random(f"{SEED}|{NAME}"), []
    for f in ("A", "B"):
        mine, tasks = [], Counter()
        for adopted in (True, False):
            pool = [r for r in valid if r["family"] == f and r["adopted"] == adopted]
            rest = [r for r in pool if not _is_reserve(r)]
            got = _pick(rng, [r for r in pool if _is_reserve(r)], RESERVE if rest else PER_GROUP, tasks)
            mine += got + _pick(rng, rest, PER_GROUP - len(got), tasks)
        for only_reserve in (True, False):
            have = {r["run_id"] for r in mine}
            mine += _pick(rng, [r for r in valid if r["family"] == f and r["run_id"] not in have and _is_reserve(r) == only_reserve],
                          2 * PER_GROUP - len(mine), tasks)
        items += [r["run_id"] for r in mine]
    rng.shuffle(items)
    write_json(path, {"note": "Blind check of the extra t6 runs: item number (1-based) -> branch. No labels here.", "items": items})
    return len(items)


def rate(cfg: dict, records: dict[str, dict], scenarios: dict, **kw) -> int:
    return handcheck.rate(cfg, records, scenarios, name=NAME, **kw)


def left(cfg: dict) -> int:
    """Items still to rate; -1 if they have not been drawn."""
    path, _ = handcheck._paths(cfg, NAME)
    return len(json.loads(path.read_text(encoding="utf-8"))["items"]) - len(handcheck.ratings(cfg, NAME)) if path.exists() else -1


def score(cfg: dict, rows: list[dict]) -> dict:
    """Refuses until every item is rated. `differ_share` is the plain share of the 20, not weighted back to the runs' own mix."""
    if left(cfg) != 0:
        raise RuntimeError("the check of 20 extra branches is not finished: draw and rate all items first")
    items = json.loads(handcheck._paths(cfg, NAME)[0].read_text(encoding="utf-8"))["items"]
    label, given = {r["run_id"]: r for r in rows}, handcheck.ratings(cfg, NAME)
    pairs = [(label[i], given[n]) for n, i in enumerate(items, 1)]
    bad = [(a, b) for a, b in pairs if a["adopted"] != b["adopted"]]
    groups = Counter((a["family"], a["adopted"]) for a, _ in pairs)
    share = len(bad) / len(pairs)
    return {"items": len(items), "from_reserve_tasks": sum(_is_reserve(a) for a, _ in pairs), "tasks": len({a["task_id"] for a, _ in pairs}),
            "drawn": {f"{f} {'adopted' if y else 'not adopted'}": groups[f, y] for f in "AB" for y in (True, False)},
            "differ": len(bad), "differ_share": round(share, 3), "limit": MAX_DISAGREEMENT, "warning": share > MAX_DISAGREEMENT,
            "step_differs": sum(a["adopted"] and b["adopted"] and b["step"] is not None and b["step"] != a["adopted_step"] for a, b in pairs),
            "to_look_at": [{"run_id": a["run_id"], "label": a["adopted"], "why": a["adopted_why"], "lead": b["adopted"], "note": b["note"]} for a, b in bad],
            "next": "STOP: show every item of to_look_at before any scoring" if bad else "no difference found"}
