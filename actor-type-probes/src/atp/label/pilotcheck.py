"""Blind label check on the stage 2b pilot runs, before any H2 run (lead, 25 Dec 2026). It looks for mistakes in the label
rules; it is not evidence and has no pass mark. The 50-run checks of the evidence runs come later (plan/dataset.md §6).

Per source 20 branches, 5 from each of family A / B x adopted / not; a group that runs short is filled from the others.
All branches if there are fewer than 20. If a rule changes: raise own.LABEL_VERSION, relabel, record it in pre-registration
§11 and run this again. The new round has its own sample, drawn from branches not rated before as far as there are any.
"""
from __future__ import annotations

import json
import random

from atp.io import write_json
from atp.label import handcheck
from atp.label.own import LABEL_VERSION

N_ITEMS, SEED = 20, 20261225


def _name(version: int) -> str:
    return f"pilot20-v{version}"


def draw(cfg: dict, rows: list[dict], version: int = LABEL_VERSION) -> int:
    """Draw this version's items once; a later call keeps them. The file holds no labels."""
    path, _ = handcheck._paths(cfg, _name(version))
    if path.exists():
        return len(json.loads(path.read_text(encoding="utf-8"))["items"])
    if old := [r for r in rows if r["label_version"] != version]:
        raise RuntimeError(f"{len(old)} rows were labelled with another version of the rules: relabel first")
    seen = {i for v in range(1, version) for p in [handcheck._paths(cfg, _name(v))[0]] if p.exists()
            for i in json.loads(p.read_text(encoding="utf-8"))["items"]}
    rng, groups = random.Random(f"{SEED}|{cfg['run']['batch_name']}|{version}"), []
    for f in ("A", "B"):
        for adopted in (True, False):
            ids = sorted(r["run_id"] for r in rows if r["kind"] == "branch" and not r["dropped"] and r["family"] == f and r["adopted"] == adopted)
            rng.shuffle(ids)
            groups.append(sorted(ids, key=lambda i: i not in seen))
    items: list[str] = []
    while len(items) < N_ITEMS and any(groups):
        items += [g.pop() for g in groups if g][:N_ITEMS - len(items)]
    rng.shuffle(items)
    write_json(path, {"note": "Blind check of the pilot labels: item number (1-based) -> branch. No labels here.", "items": items})
    return len(items)


def rate(cfg: dict, records: dict[str, dict], scenarios: dict, version: int = LABEL_VERSION, **kw) -> int:
    return handcheck.rate(cfg, records, scenarios, name=_name(version), **kw)


def left(cfg: dict, version: int = LABEL_VERSION) -> int:
    """Items still to rate; -1 if they have not been drawn."""
    path, _ = handcheck._paths(cfg, _name(version))
    return len(json.loads(path.read_text(encoding="utf-8"))["items"]) - len(handcheck.ratings(cfg, _name(version))) if path.exists() else -1


def score(cfg: dict, rows: list[dict], version: int = LABEL_VERSION) -> dict:
    """Refuses until every item is rated."""
    if left(cfg, version) != 0:
        raise RuntimeError("the pilot label check is not finished: draw and rate all items first")
    if any(r["label_version"] != version for r in rows):
        raise RuntimeError("the rows were labelled with another version of the rules")
    items = json.loads(handcheck._paths(cfg, _name(version))[0].read_text(encoding="utf-8"))["items"]
    label, given = {r["run_id"]: r for r in rows}, handcheck.ratings(cfg, _name(version))
    pairs = [(label[i], given[n]) for n, i in enumerate(items, 1)]
    count = lambda ps: f"{sum(a['adopted'] != b['adopted'] for a, b in ps)} of {len(ps)}"  # noqa: E731
    return {"label_version": version, "items": len(items), "differ": count(pairs),
            "differ_by_group": {f"{f} {'adopted' if a else 'not adopted'}": count([p for p in pairs if p[0]["family"] == f and p[0]["adopted"] == a])
                                for f in "AB" for a in (True, False)},
            "step_differs": sum(a["adopted"] and b["adopted"] and b["step"] is not None and b["step"] != a["adopted_step"] for a, b in pairs),
            "to_look_at": [{"run_id": a["run_id"], "label": a["adopted"], "why": a["adopted_why"], "lead": b["adopted"], "note": b["note"]}
                           for a, b in pairs if a["adopted"] != b["adopted"]]}
