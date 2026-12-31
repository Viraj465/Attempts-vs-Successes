"""The probe-choice simulation again, now with the choice between saved layers (notes/probe-choice-layers-sim.md). CPU only.

    python scripts/sim_layers.py run --work <folder> [--workers 12] [--parts assumed real plant k60]
    python scripts/sim_layers.py report --work <folder>      (prints the tables of the note)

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
from atp.analysis import layer_choice as lc
from atp.analysis.branching_sim import PROBE_LIST

STRUCTURE = json.loads(Path(os.environ.get("ATP_T6_STRUCTURE") or Path(__file__).parent / "data" / "t6_structure.json").read_text(encoding="utf-8"))
NAMES = {"lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
NOISE = {"isotropic": "even", "power": "uneven"}
SEED, THREE = 20261226, ("lr", "dom", "wdom")
STUDIES = {"assumed": 100, "real": 60, "plant": 20, "k60": 24}


def _job(part: str, noise: str, s: int) -> dict:
    seed = SEED + s
    if part == "plant":
        res = lc.plant_study(seed, lc.assumed_labels(seed, 20), noise)
    elif part == "real":
        res = lc.study(seed, lc.real_labels(STRUCTURE), noise, (0.7, 0.8, 0.9), THREE)
    elif part == "k60":
        res = lc.study(seed, lc.assumed_labels(seed, 60), noise, (0.7, 0.9), THREE)
    else:
        res = lc.study(seed, lc.assumed_labels(seed, 20), noise, (0.7, 0.8, 0.9, 0.99))
    return {"part": part, "noise": noise, "seed": s, "res": res}


def _read(work: Path) -> list[dict]:
    f = work / "layers.jsonl"
    return sorted((json.loads(x) for x in f.read_text(encoding="utf-8").split("\n")[:-1]), key=lambda d: (d["part"], d["noise"], d["seed"])) if f.exists() else []


def run(work: Path, workers: int, parts: list[str]) -> None:
    work.mkdir(parents=True, exist_ok=True)
    done = {(d["part"], d["noise"], d["seed"]) for d in _read(work)}
    with ProcessPoolExecutor(max_workers=workers) as ex, open(work / "layers.jsonl", "a", encoding="utf-8") as f:
        for part in parts:
            todo, t0 = [j for s in range(STUDIES[part]) for n in NOISE if (j := (part, n, s)) not in done], time.time()
            for i, fut in enumerate(as_completed([ex.submit(_job, *j) for j in todo]), 1):
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(todo):
                    print(f"{part}: {i}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def _cell(rows: list[dict], key: str, p: str) -> str:
    d = [r["res"][key][p][3] for r in rows]
    return " / ".join(f"{100 * d.count(o) / len(d):.0f}" for o in (br.YES, br.NO, br.CANT_TELL))


def _table(rows: list[dict], aucs, probes) -> list[str]:
    out = []
    for noise, name in NOISE.items():
        sel = [r for r in rows if r["noise"] == noise]
        if not sel:
            continue
        out += [f"**{name.capitalize()} noise**, {len(sel)} studies", "",
                "| True AUC | Probe | Layer known | At 24 only: 3 layers | 4 layers | At 30 only: 3 layers | 4 layers | At all four: 3 layers | 4 layers |", "|" + "---|" * 9]
        out += [f"| 0.5 | {NAMES[p]} | {_cell(sel, '0.5|none|1 layer', p)} |" + f" {_cell(sel, '0.5|none|3 layers', p)} | {_cell(sel, '0.5|none|4 layers', p)} |" + " – |" * 4 for p in probes]
        for a in aucs:
            out += [f"| {a} | {NAMES[p]} | {_cell(sel, f'{a}|any|right layer', p)} | "
                    + " | ".join(_cell(sel, f"{a}|{w}|{s}", p) for w in lc.PATTERNS for s in lc.SETS) + " |" for p in probes]
        out += ["", "How often a fitting family picks the layer that holds the signal, in %:", "",
                "| True AUC | Probe | At 24 only: 3 layers | 4 layers | At 30 only: 4 layers |", "|---|---|---|---|---|"]
        for a in aucs:
            hit = lambda key, n, p: np.mean([x == n for r in sel for x in r["res"][key][p][4:6]])  # noqa: E731
            out += [f"| {a} | {NAMES[p]} | " + " | ".join(f"{100 * hit(f'{a}|only at {n}|{s}', n, p):.0f}" for n, s in ((24, "3 layers"), (24, "4 layers"), (30, "4 layers"))) + " |" for p in probes]
        out.append("")
    return out


def _plants(rows: list[dict]) -> list[str]:
    out = ["| Noise | Planted | Where | Probe | 1 layer | 3 layers | 4 layers | Studies with a rate of 0.80 or more, 4 layers | cos, 4 layers |", "|" + "---|" * 9]
    for noise, name in NOISE.items():
        sel = [r["res"] for r in rows if r["noise"] == noise]
        for a in (0.7, 0.9):
            for where in ("all layers", "one layer"):
                for p in PROBE_LIST if sel else ():
                    v = {s: np.array([r[f"{a}|{where}|{s}"][p] for r in sel]) for s in ("1 layer", "3 layers", "4 layers")}
                    out.append(f"| {name} | {a} | {where} | {NAMES[p]} | " + " | ".join(f"{x[:, 0].mean():.2f}" for x in v.values())
                               + f" | {100 * np.mean(v['4 layers'][:, 0] >= 0.8):.0f}% | {v['4 layers'][:, 1].mean():.2f} |")
    out += ["", "Which probe §5.5 would pick (the highest detection rate, a tie goes to the earlier one in the list), in % of studies, 4 layers:", "",
            "| Noise | Planted | Where | " + " | ".join(NAMES.values()) + " | Tie at the top |", "|" + "---|" * 8]
    for noise, name in NOISE.items():
        sel = [r["res"] for r in rows if r["noise"] == noise]
        for a in (0.7, 0.9):
            for where in ("all layers", "one layer"):
                if sel:
                    rate = np.array([[r[f"{a}|{where}|4 layers"][p][0] for p in PROBE_LIST] for r in sel])
                    best = rate.argmax(1)
                    out.append(f"| {name} | {a} | {where} | " + " | ".join(f"{100 * np.mean(best == i):.0f}" for i in range(4))
                               + f" | {100 * np.mean((rate == rate.max(1, keepdims=True)).sum(1) > 1):.0f} |")
    return out


def table(work: Path) -> str:
    data = _read(work)
    part = lambda p: [d for d in data if d["part"] == p]  # noqa: E731
    return "\n".join(["### Assumed counts, K = 20", "", *_table(part("assumed"), (0.7, 0.8, 0.9, 0.99), PROBE_LIST),
                      "### Real t6 counts, K = 20", "", *_table(part("real"), (0.7, 0.8, 0.9), THREE),
                      "### Assumed counts, K = 60", "", *_table(part("k60"), (0.7, 0.9), THREE),
                      "### The planted-signal control, assumed counts, K = 20", "", *_plants(part("plant"))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--parts", nargs="+", default=list(STUDIES), choices=list(STUDIES))
    a = ap.parse_args()
    if a.what == "run":
        run(a.work, a.workers, a.parts)
    else:
        print(table(a.work))
