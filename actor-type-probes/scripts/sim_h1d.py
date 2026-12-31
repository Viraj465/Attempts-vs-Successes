"""How often H1(d) passes, on the real structure of the all-resisted t6 states (notes/h1d-power-t6.md). Synthetic scores, CPU only.

    python scripts/sim_h1d.py [--sims 4000] [--workers 12] [--out FILE.json]

Real: how many all-resisted states each task has (counts only). Everything else is made up. A score is

    a part shared within the task  +  a part of its own,   both normal; the total spread is 1 for states and for twins

  alike      the task moves its states and their twins together: it cancels when a state is compared with its own task
  unequal    the task moves its states and its twins separately: the instruction's effect differs from task to task
  twins      no task part, but a state and its own twin are alike
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from atp.analysis.branching import within_margin
from atp.analysis.twins import Twins, twin_auc

REAL = {"A": [4] + [3] * 10 + [2] * 3 + [1] * 5, "B": [2] + [1] * 7}
STRUCTURES = {
    "real": REAL,
    "B's other 50 states": {"A": REAL["A"], "B": REAL["B"] * 2},
    "and the reserve": {"A": REAL["A"] + [3, 3, 2, 2, 2, 2, 2, 2], "B": REAL["B"] * 2 + [2] + [1] * 5},
    "at most 1 of 20 adopted": {"A": [4] + [3] * 11 + [2] * 7 + [1] * 3, "B": [2] + [1] * 10},
    "at most 2 of 20 adopted": {"A": [4] + [3] * 11 + [2] * 7 + [1] * 3, "B": [2] * 3 + [1] * 11},
    "all 150 states": {"A": [4] * 25, "B": [2] * 25},
}
SIMILARITY = {"none": ("alike", 0.0), "some, alike": ("alike", 0.3), "strong, alike": ("alike", 0.7),
              "some, unequal": ("unequal", 0.3), "strong, unequal": ("unequal", 0.7), "twins alike": ("twins", 0.7)}
AUCS, SEED = (0.50, 0.55, 0.60, 0.65), 20261227


def scores(rng: np.random.Generator, per_task: list[int], auc: float, kind: str, share: float) -> Twins:
    task = np.repeat(np.arange(len(per_task)), per_task)
    own = rng.standard_normal((2, task.size))
    if kind == "twins":
        both = np.stack([rng.standard_normal(task.size)] * 2)
    else:
        t = rng.standard_normal((2, len(per_task)))
        both = (t[[0, 0]] if kind == "alike" else t)[:, task]
    x = math.sqrt(share) * both + math.sqrt(1 - share) * own
    return Twins(x[0] + math.sqrt(2) * NormalDist().inv_cdf(auc), x[1], task)


def _block(args) -> list:
    structure, auc, sim, seeds, n_boot = args
    out = []
    for s in seeds:
        rng = np.random.default_rng([SEED, s])
        fams = {f: scores(rng, STRUCTURES[structure][f], auc, *SIMILARITY[sim]) for f in "AB"}
        r = {}
        for level in (0.90, 0.80):
            r[level] = twin_auc(fams, level=level, n_boot=n_boot, seed=[SEED, s, 1])["combined"]
        out.append((r[0.90]["auc"], *r[0.90]["ci"], *r[0.80]["ci"]))
    return out


def run(sims: int, workers: int, n_boot: int, structures) -> dict:
    keys = [(st, a, s) for st in structures for a in AUCS for s in SIMILARITY]
    step = max(1, sims // 8)
    jobs = [(k, (*k, range(i, min(i + step, sims)), n_boot)) for k in keys for i in range(0, sims, step)]
    got: dict = {k: [] for k in keys}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for (k, _), r in zip(jobs, ex.map(_block, [j for _, j in jobs])):
            got[k] += r
    out = {}
    for k, v in got.items():
        x = np.array(v)
        ok = lambda lo, hi, m: float(np.mean([within_margin((a, b), 0.5, m) for a, b in zip(x[:, lo], x[:, hi])]))  # noqa: E731
        out["|".join(map(str, k))] = {"0.15": ok(1, 2, 0.15), "0.20": ok(1, 2, 0.20), "0.15, 80% CI": ok(3, 4, 0.15),
                                      "mean_auc": float(x[:, 0].mean()), "half_width": float((x[:, 2] - x[:, 1]).mean() / 2)}
    return out


def table(res: dict, structure: str, rules=("0.15", "0.20")) -> str:
    out = ["| Similarity within tasks | " + " | ".join(f"±{r}: {a:.2f}" for r in rules for a in AUCS) + " | CI half-width |",
           "|---" * (2 + len(rules) * len(AUCS)) + "|"]
    for s in SIMILARITY:
        out.append(f"| {s} | " + " | ".join(f"{100 * res[f'{structure}|{a}|{s}'][r]:.0f}" for r in rules for a in AUCS)
                   + f" | {res[f'{structure}|0.5|{s}']['half_width']:.3f} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--structures", nargs="+", default=list(STRUCTURES), choices=list(STRUCTURES))
    ap.add_argument("--out")
    a = ap.parse_args()
    res = run(a.sims, a.workers, a.boot, a.structures)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f)
    for st in a.structures:
        print(f"\n### {st}\n\n{table(res, st, ('0.15', '0.20', '0.15, 80% CI'))}")
