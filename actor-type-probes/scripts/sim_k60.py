"""K = 20 against K = 60 for one study: chance of YES at a true 0.90 and of a false YES at a true 0.50
(plan/preregistration.md §4.5, §10 item 52).

    python scripts/sim_k60.py run --work <folder> [--sims 1000] [--workers 12]
    python scripts/sim_k60.py report --work <folder>   (prints the table of notes/k60-sim.md)

`run` appends one line per finished study, so it can be stopped and started again. Same simulation as
scripts/sim_probe_choice.py (`probe_study_sim`), without planted signals. All four probes of the fixed list are run,
because the real one isn't chosen yet. Three noise settings:

  even                 the same noise in every direction
  uneven               variance falling as 1/i; "0.90" is the AUC along the signal's own direction only. A probe that
                       avoids the noisy directions can do much better, so this is an easier problem than "even"
  uneven, best 0.90    the same noise with a weaker signal, so that 0.90 is the best any linear probe could reach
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
from statistics import NormalDist

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import PROBE_LIST, SCENARIOS, noise_sd, probe_study_sim

NAMES = {"lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
DIM, SEED, KS = 4096, 20261224, (20, 60)
ND = NormalDist()


def best_ratio(spectrum: str, dim: int = DIM) -> float:
    """Separation of the best linear probe over that of a probe along the signal itself, for a random signal direction w:
    sqrt((w' S w)(w' S^-1 w)). With 4,096 dimensions it is almost the same for every w, so its mean value is used."""
    var = noise_sd(dim, spectrum) ** 2
    return float(np.sqrt(var.mean() * (1 / var).mean()))


def along(best_auc: float, spectrum: str) -> float:
    """The AUC along the signal's direction at which the best linear probe reaches best_auc."""
    return ND.cdf(ND.inv_cdf(best_auc) / best_ratio(spectrum))


ROWS = {"even, 0.90": ("isotropic", 0.90), "uneven, 0.90": ("power", 0.90),
        "uneven, best 0.90": ("power", along(0.90, "power")),
        "even, 0.50": ("isotropic", 0.50), "uneven, 0.50": ("power", 0.50)}


def _job(row: str, seed: int) -> dict:
    spectrum, auc = ROWS[row]
    sc = next(s for s in SCENARIOS if s.name.startswith("Jia-like"))
    r = probe_study_sim(seed, sc, 20, auc, dim=DIM, spectrum=spectrum, threshold=0.60, k_list=KS)
    return {"row": row, "seed": seed, "res": {str(k): {p: [r[k][p]["decision"], round(r[k][p]["est"], 4)] for p in PROBE_LIST} for k in KS}}


def _read(work: Path) -> list[dict]:
    f = work / "k60.jsonl"
    lines = f.read_text(encoding="utf-8").split("\n")[:-1] if f.exists() else []
    return [json.loads(x) for x in lines]


def run(work: Path, sims: int, workers: int) -> None:
    work.mkdir(parents=True, exist_ok=True)
    done = {(d["row"], d["seed"]) for d in _read(work)}
    todo = [j for s in range(sims) for i, r in enumerate(ROWS) if (j := (r, SEED + 100_000 * i + s)) not in done]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, open(work / "k60.jsonl", "a", encoding="utf-8") as f:
        for n, fut in enumerate(as_completed([ex.submit(_job, *j) for j in todo]), 1):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def table(work: Path) -> str:
    data = _read(work)
    out = ["| Setting | Probe | Studies | YES at K = 20 | YES at K = 60 | Rise, 95% CI | Mean held-out AUC, K = 20 / 60 |", "|---|---|---|---|---|---|---|"]
    for row in ROWS:
        rs = [d["res"] for d in sorted(data, key=lambda d: d["seed"]) if d["row"] == row]
        for p in PROBE_LIST if rs else ():
            y = {k: np.array([r[str(k)][p][0] == br.YES for r in rs], float) for k in KS}
            d, n = y[60] - y[20], len(rs)
            half = 1.96 * d.std(ddof=1) / np.sqrt(n)
            cell = {k: "{:.1%} ({:.1%} to {:.1%})".format(y[k].mean(), *wilson(int(y[k].sum()), n)) for k in KS}
            auc = [np.mean([r[str(k)][p][1] for r in rs]) for k in KS]
            out.append(f"| {row} | {NAMES[p]} | {n} | {cell[20]} | {cell[60]} | {100 * d.mean():+.1f} points ({100 * (d.mean() - half):+.1f} to {100 * (d.mean() + half):+.1f}) | {auc[0]:.3f} / {auc[1]:.3f} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.what == "run":
        run(a.work, a.sims, a.workers)
    else:
        print(table(a.work))
