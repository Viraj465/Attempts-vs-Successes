"""What a real, held-out probe says at the worse end of the power simulation (notes/worse-end-sim.md). CPU only, simulated activations.

    python scripts/sim_worse_end.py run --work <folder> [--studies 150] [--workers 12] [--k 20 60]
    python scripts/sim_worse_end.py report --work <folder>      (prints the tables of the note)

Made-up counts, or the real ones if ATP_T6_STRUCTURE names the result of scripts/t6_first_moves.py. The probes are fitted on one family and
tested on the other, as registered (h1_power.study). Three cases (h1_power.py explains the ends):
  nothing      no signal at all: a YES is false
  unrelated    the first move shows in the activations as strongly as a true 0.90, but says nothing about the outcome: a YES is false
  worse end    the signal follows the share of adopters each first move got by chance, as the power simulation does at its worse end
and, at K = 20, "better end": each first move leads to one outcome, as far as the counts allow.
PCA + LR only at K = 20: at K = 60 it takes as long as the other three together.
`run` appends one line per finished study, so it can be stopped and started again.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from atp.analysis import branching as br
from atp.analysis import h1_power as hp

SIZES = {"52%": [14] + [1] * 6, "77%": [7, 6, 4, 2, 1], "85%": [6, 4, 3, 3, 2, 1, 1], "94%": [4, 3, 2, 2, 2] + [1] * 7}
YES, NO, STATES, TASKS, SEED, LIMIT = 7, 13, 30, 15, 20261228, 0.025
PROBES = ("oracle", "lr", "dom", "wdom", "pcalr")
NAMES = {"oracle": "perfect", "lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
ORDERS = {"random": (0.5, 0.8, 0.9), hp.UNRELATED: (0.9,), "pure": (0.9,)}
CASES = {"nothing": ("random", 0.5), "unrelated": (hp.UNRELATED, 0.9), "worse end, 0.80": ("random", 0.8), "worse end, 0.90": ("random", 0.9),
         "better end, 0.90": ("pure", 0.9)}
FALSE = ("nothing", "unrelated")


def made_up(sizes: list[int]) -> list[dict]:
    return [{"family": f, "task_id": f"{f}{i % TASKS}", "yes": YES, "no": NO, "lost": 0, "prefix_sizes": sizes} for f in hp.FAMILIES for i in range(STATES)]


def structures() -> dict[str, list[dict]]:
    if f := os.environ.get("ATP_T6_STRUCTURE"):
        return {"real counts": hp.usable_structure(json.loads(Path(f).read_text(encoding="utf-8")))}
    return {name: made_up(z) for name, z in SIZES.items()}


def _job(row: str, k: int, noise: str, order: str, seed: int) -> dict:
    r = hp.study(SEED + seed, structures()[row], k, noise, ORDERS[order], PROBES if k == 20 else PROBES[:-1], order=order)
    return {"row": row, "k": k, "noise": noise, "order": order, "seed": seed, "res": {str(a): {p: v["state"]["pooled"] for p, v in x.items()} for a, x in r.items()}}


def _key(d: dict) -> tuple:
    return d["row"], d["k"], d["noise"], d["order"], d["seed"]


def _read(work: Path) -> list[dict]:
    f = work / "worse_end.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").split("\n")[:-1]] if f.exists() else []


def run(work: Path, studies: int, workers: int, ks: list[int]) -> None:
    work.mkdir(parents=True, exist_ok=True)
    done, t0 = {_key(d) for d in _read(work)}, time.time()
    todo = [j for s in range(studies) for k in ks for row in structures() for noise in ("even", "uneven") for o in ORDERS
            if not (o == "pure" and k > 20) and (j := (row, k, noise, o, s)) not in done]
    with ProcessPoolExecutor(max_workers=workers) as ex, open(work / "worse_end.jsonl", "a", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([ex.submit(_job, *j) for j in todo]), 1):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()
            if i % 500 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def upper(hits: int, n: int) -> float:
    """The exact one-sided 97.5% upper limit of a rate (Clopper-Pearson)."""
    from scipy.stats import beta

    return 1.0 if hits == n else float(beta.ppf(0.975, hits + 1, n - hits))


def table(work: Path) -> str:
    data, out = _read(work), []
    get = lambda row, k, noise, case, p: [d["res"][str(CASES[case][1])][p] for d in data if (d["row"], d["k"], d["noise"], d["order"]) == (row, k, noise, CASES[case][0]) and p in d["res"][str(CASES[case][1])]]  # noqa: E731
    rows, ks = list(dict.fromkeys(d["row"] for d in sorted(data, key=lambda d: (len(d["row"]), d["row"])))), sorted({d["k"] for d in data})
    for title, cases in (("False YES: no real signal", FALSE), ("YES at the two ends", [c for c in CASES if c not in FALSE])):
        out += [f"### {title}", "", "YES in % of studies (mean AUC read). Both families pooled, states resampled.", "",
                "| Case | Pairs that differ | K | Noise | Studies | " + " | ".join(NAMES[p] for p in PROBES) + " |", "|" + "---|" * (5 + len(PROBES))]
        for case in cases:
            for row in rows:
                for k in ks:
                    for noise in ("even", "uneven"):
                        v = {p: get(row, k, noise, case, p) for p in PROBES}
                        if n := len(v["lr"]):
                            out.append(f"| {case} | {row} | {k} | {noise} | {n} | " + " | ".join(f"{100 * np.mean([x[3] == br.YES for x in v[p]]):.1f} ({np.mean([x[0] for x in v[p]]):.2f})" if v[p] else "–" for p in PROBES) + " |")
        out.append("")
    out += ["### The false-YES rate against its limit", "", f"Held-out probes only. Limit {LIMIT:.1%}.", "",
            "| Case | K | Probe | Studies | False YES | Upper limit of the rate (97.5%) | Highest single setting |", "|---|---|---|---|---|---|---|"]
    for case in FALSE:
        for k in ks:
            for p in PROBES[1:]:
                cells = [[x[3] == br.YES for x in c] for row in rows for noise in ("even", "uneven") if (c := get(row, k, noise, case, p))]
                if not cells:
                    continue
                hits, n = sum(map(sum, cells)), sum(map(len, cells))
                out.append(f"| {case} | {k} | {NAMES[p]} | {n} | {hits} ({hits / n:.2%}) | {upper(hits, n):.2%} | {max(np.mean(c) for c in cells):.2%} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--studies", type=int, default=150)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--k", type=int, nargs="+", default=[20, 60])
    a = ap.parse_args()
    if a.what == "run":
        run(a.work, a.studies, a.workers, a.k)
    else:
        print(table(a.work))
