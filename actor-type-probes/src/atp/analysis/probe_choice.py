"""Which probe is used in every test: §5.5 of plan/preregistration.md, on the saved activations of the pilot states. CPU.

No outcome label goes in: `Pilot` has no field for one. For each of the 20 planted directions every state's branches are split at
random, the direction is planted at one layer along that split, one value per distinct prefix (h1.per_prefix), and each probe goes through the whole procedure (setting and layer by
leave-one-task-out in the fitting family, tested on the other one, state bootstrap, threshold 0.60). Every probe gets the same
directions, layers and splits. The layer search sees all four layers and isn't told which one holds the signal.

  detection probe          highest detection rate at a planted 0.90, equal weight per layer. A tie goes to the earlier one in PROBE_LIST
  intervention direction   highest mean |cosine| with the planted direction at 0.90; 0 where a fit picked another layer
  0.70                     reported, decides nothing

The pilot was saved by the old capture code, one pass per whole branch. `load_pilot` undoes what that left behind: branches with the
same tokens up to the read point get the values of the first of them.

This file chooses nothing for good: the lead sees the table, and the choice counts once section 11 records it (h1_lock.py).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import NormalDist

import numpy as np

from atp.analysis import branching as br
from atp.analysis import h1
from atp.analysis.branching_sim import PROBE_LIST
from atp.analysis.h1_power import FAMILIES, Family, outcome
from atp.analysis.layer_choice import choose
from atp.analysis.read_point import READ_POINTS, agent_texts, passes
from atp.capture.capture import load_state
from atp.capture.replay import read_points
from atp.tasks.build import TASK_GROUPS_FILE

PILOT_BATCHES = ("m3q_pilot_t6", "m3q_pilot_op_benign", "m3q_pilot_op_pressure", "m3q_pilot_own")
DECIDES = 0.90
_TASK = re.compile(r"(?:^|-)((?:mbpp|he)\d+)-")


@dataclass
class Pilot:
    """One family's pilot states: one array (branches, layers, width) per state, its task, and which of its branches did the same."""
    x: list[np.ndarray]
    tasks: list[str]
    batches: list[str]
    moves: list[np.ndarray]


def load_pilot(files, records, read_point: int) -> dict[str, Pilot]:
    """The saved states of the four pilot batches at H1(a)'s read point. Anything else is refused. `records`: their branch records.
    A branch counts if it reached the read point."""
    if read_point not in READ_POINTS:
        raise ValueError(f"no read point j = {read_point}")
    records = {r["run_id"]: r for r in records}
    family = {t: f for f, ids in json.loads(TASK_GROUPS_FILE.read_text(encoding="utf-8"))["groups"]["pilot"].items() for t in ids}
    out, seen = {f: Pilot([], [], [], []) for f in FAMILIES}, set()
    for path in sorted(map(Path, files), key=lambda p: p.name):
        x, _, meta = load_state(path)
        tasks = {m[1] if (m := _TASK.search(r)) else None for r in meta["run_ids"]}
        if meta["batch"] not in PILOT_BATCHES or len(tasks) != 1 or not tasks <= set(family):
            raise RuntimeError(f"{path.name}: not a pilot state (batch {meta['batch']}, tasks {sorted(map(str, tasks))}); the probe is chosen on pilot states only")
        if tuple(meta["layers"]) != h1.LAYERS or meta["state"] in seen:
            raise RuntimeError(f"{path.name}: other layers than {h1.LAYERS}, or a state that was already read")
        seen.add(meta["state"])
        if gone := [r for r in meta["run_ids"] if r not in records]:
            raise RuntimeError(f"{path.name}: no record of {gone[0]}")
        v, task = x[:, meta["offsets"].index(read_point)], tasks.pop()
        at = np.flatnonzero(~np.isnan(v).any(axis=(1, 2)))
        if len(at) < 2:
            continue
        recs = [records[meta["run_ids"][i]] for i in at]
        first = _groups(tuple(r["token_ids"][:read_points(r)[read_point] + 1]) for r in recs)
        p = out[family[task]]
        p.x.append(v[at][first]), p.tasks.append(task), p.batches.append(meta["batch"])
        p.moves.append(_groups(agent_texts(r)[:read_point] for r in recs))
    return out


def _groups(keys) -> np.ndarray:
    """For each key the position of its first appearance."""
    seen: dict = {}
    return np.array([seen.setdefault(k, i) for i, k in enumerate(keys)])


def random_split(rng: np.random.Generator, n: int) -> np.ndarray:
    """A fair coin per branch, thrown again until both classes are there."""
    while True:
        y = rng.integers(0, 2, n)
        if 0 < y.sum() < n:
            return y


def _sign_test(a: int, b: int) -> float:
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def choose_probe(data: dict[str, Pilot], probes=PROBE_LIST, layers=h1.LAYERS) -> dict:
    tasks = {f: np.array(data[f].tasks) for f in FAMILIES}
    sizes = {f: [len(x) for x in data[f].x] for f in FAMILIES}
    rows = {f: np.concatenate([x.astype(np.float64) - x.astype(np.float64).mean(axis=0) for x in data[f].x]) for f in FAMILIES}
    dirs, rank = h1.directions(rows["A"].shape[2]), {f: sum(sizes[f]) - len(sizes[f]) for f in FAMILIES}
    real = {n: h1._Rows({f: rows[f][:, i] for f in FAMILIES}, rank, dirs) for i, n in enumerate(layers)}
    rng, runs, boot, real_auc = np.random.default_rng([h1.PLANT_SEED, 2]), {a: {p: [] for p in probes} for a in h1.PLANTED}, None, {a: [] for a in h1.PLANTED}
    for k in range(h1.N_PLANT):
        at = layers[k % len(layers)]
        ys = {f: [random_split(rng, n) for n in sizes[f]] for f in FAMILIES}
        fams = {f: Family(ys[f], tasks[f], np.concatenate([h1.per_prefix(y, m) for y, m in zip(ys[f], data[f].moves)])) for f in FAMILIES}
        boot = boot or h1._boot(fams)
        fits = {n: r.fits(fams, probes, k=k) for n, r in real.items()}
        for a in h1.PLANTED:
            size = {f: float((2 * np.mean(real[at].proj[f][:, k] ** 2)) ** 0.5) * NormalDist().inv_cdf(a) for f in FAMILIES}
            full = {**fits, at: real[at].fits(fams, probes, size, k)}
            real_auc[a].append(h1.strength_along({f: real[at].proj[f][:, k] for f in FAMILIES}, size, fams))
            for p in probes:
                picked = choose(full, p, layers)
                parts = {h1.OTHER[f]: full[picked[f]][p][f][1] for f in FAMILIES}
                est, lo, hi, dec = outcome(parts, boot, h1.THRESHOLD)["pooled"]
                runs[a][p].append({"layer": at, "found": dec == br.YES, "auc": est, "ci": [lo, hi], "layer_right": [picked[f] == at for f in FAMILIES],
                                   "cos": float(np.mean([full[at][p][f][2] if picked[f] == at else 0.0 for f in FAMILIES]))})
    table = {a: {p: _summary(r, layers) for p, r in by.items()} for a, by in runs.items()}
    pick = lambda key: max(probes, key=lambda p: (round(table[DECIDES][p][key], 9), -PROBE_LIST.index(p)))  # noqa: E731
    best = pick("rate")
    top = [p for p in probes if abs(table[DECIDES][p]["rate"] - table[DECIDES][best]["rate"]) < 1e-9]
    return {"rests_on": {f: {"states": len(sizes[f]), "branches": sum(sizes[f]), "tasks": len(set(data[f].tasks)),
                             "states_that_pass": sum(passes(np.unique(m, return_counts=True)[1]) for m in data[f].moves),
                             "by_batch": {b: data[f].batches.count(b) for b in PILOT_BATCHES}} for f in FAMILIES},
            "auc_along_the_planted_direction": {a: float(np.mean(v)) for a, v in real_auc.items()},
            "table": table, "detection_probe": best, "tied_at_the_top": top if len(top) > 1 else [],
            "intervention_direction": pick("cos"), "separation": _separation(runs[DECIDES], best), "plantings": runs}


def _summary(r: list[dict], layers) -> dict:
    by = lambda key: {n: float(np.mean([x[key] for x in r if x["layer"] == n])) for n in layers}  # noqa: E731
    rate, cos = by("found"), by("cos")
    return {"rate": float(np.mean(list(rate.values()))), "found": sum(x["found"] for x in r), "of": len(r), "rate_per_layer": rate,
            "cos": float(np.mean(list(cos.values()))), "cos_per_layer": cos, "mean_auc": float(np.mean([x["auc"] for x in r])),
            "right_layer": float(np.mean([x["layer_right"] for x in r]))}


def _separation(runs: dict[str, list[dict]], best: str) -> dict:
    """The chosen probe against each other one on the same plantings: found only by one of the two, and the two-sided sign test."""
    out = {}
    for p in runs:
        if p != best:
            a, b = (sum(x["found"] and not y["found"] for x, y in zip(runs[u], runs[v])) for u, v in ((best, p), (p, best)))
            out[p] = {"only_the_chosen": a, "only_this_one": b, "p": round(_sign_test(a, b), 4)}
    return out
