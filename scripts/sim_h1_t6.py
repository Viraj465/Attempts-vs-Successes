"""Power of H1(a) on the real t6 structure (notes/h1-power-t6.md). CPU only, simulated activations only.

    python scripts/sim_h1_t6.py run --work <folder> [--workers 12] [--parts oracle fit20 fit60 without pca]
    python scripts/sim_h1_t6.py report --work <folder>      (prints the tables of the note)

`run` appends one line per finished study, so it can be stopped and started again.

ATP_T6_STRUCTURE names the result of scripts/t6_first_moves.py. Then every study is made at both ends (h1_power.ORDERS), the report
shows both. The worse one decides K = 60 only; if even the better one is under 80% at a true 0.90, the lead sees it before any GPU run
[lead, 28 Dec 2026]. The worse end is not a fair picture of a real signal (h1_power.py, notes/worse-end-sim.md). The YES rates don't include the text baselines that D also has to beat
later than j = 1, so they are an upper limit for a YES on H1(a).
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

STRUCTURE = hp.usable_structure(json.loads(Path(os.environ.get("ATP_T6_STRUCTURE") or Path(__file__).parent / "data" / "t6_structure.json").read_text(encoding="utf-8")))
ENDS = hp.ORDERS if any("prefix_sizes" in s for s in STRUCTURE) else hp.ORDERS[:1]
AUCS, SEED = (0.5, 0.7, 0.8, 0.9), 20261225
FIT = ("lr", "dom", "wdom")
NAMES = {"oracle": "Perfect probe", "lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
PARTS = {"oracle": ((20, 60), ("oracle",), 500, ("even",), 8, (False, True)),
         "fit20": ((20,), FIT, 300, hp.NOISES, 4096, (False,)),
         "fit60": ((60,), FIT, 60, hp.NOISES, 4096, (False,)),
         "without": ((20,), FIT, 300, ("even", "uneven"), 4096, (True,)),
         "pca": ((20,), ("pcalr",), 100, hp.NOISES, 4096, (False,))}


def single_a(s: dict) -> bool:
    return s["family"] == "A" and s["yes"] == 1


def _job(part: str, k: int, noise: str, without: bool, order: str, seed: int) -> dict:
    _, probes, _, _, dim, _ = PARTS[part]
    aucs = AUCS if noise != "uneven, best" else AUCS[1:]
    r = hp.study(SEED + seed, STRUCTURE, k, noise, aucs, probes, dim=dim, skip=single_a if without else (lambda s: False), order=order)
    return {"part": part, "k": k, "noise": noise, "without": without, "order": order, "seed": seed, "res": {str(a): v for a, v in r.items()}}


def _key(d: dict) -> tuple:
    return d["part"], d["k"], d["noise"], d["without"], d.get("order", hp.ORDERS[0]), d["seed"]


def _read(work: Path) -> list[dict]:
    f = work / "h1.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").split("\n")[:-1]] if f.exists() else []


def run(work: Path, workers: int, parts: list[str]) -> None:
    work.mkdir(parents=True, exist_ok=True)
    done = {_key(d) for d in _read(work)}
    for part in parts:
        ks, _, n, noises, _, withouts = PARTS[part]
        todo = [j for s in range(n) for k in ks for noise in noises for wo in withouts for o in ENDS if (j := (part, k, noise, wo, o, s)) not in done]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex, open(work / "h1.jsonl", "a", encoding="utf-8") as f:
            for i, fut in enumerate(as_completed([ex.submit(_job, *j) for j in todo]), 1):
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"{part}: {i}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def _rates(rows: list[dict], auc: float, probe: str, where: str, boot: str = "task") -> tuple[list[float], float, float, int]:
    v = [d["res"][str(auc)][probe][boot][where] for d in rows if str(auc) in d["res"]]
    return ([float(np.mean([x[3] == o for x in v])) for o in (br.YES, br.NO, br.CANT_TELL)], float(np.mean([x[0] for x in v])),
            float(np.mean([x[2] - x[1] for x in v])), len(v))


def _cell(r) -> str:
    return " / ".join(f"{100 * x:.0f}" for x in r[0])


def table(work: Path) -> str:
    """The tables of one end after the other, then the worse one of the two."""
    data = sorted(_read(work), key=_key)
    by = {o: [d for d in data if _key(d)[4] == o] for o in hp.ORDERS}
    if not by["random"] and len(ENDS) == 1:
        return _tables(data)
    says = {"pure": "## End 1: each first move leads to one outcome, as far as the counts allow", "random": "## End 2: outcomes spread over the first moves by chance"}
    return "\n\n".join(["\n".join(_worse(by)), *(f"{says[o]}\n\n{_tables(by[o])}" for o in hp.ORDERS)])


def _worse(by: dict[str, list[dict]]) -> list[str]:
    """YES on both families pooled, at both ends, and the stop: even the better end under 80%."""
    out, at_90 = ["## Both ends", "", "The worse one decides K = 60 only.", "", "In % of studies. At a true 0.5 a YES is false, so there the higher rate is the worse one.", "",
           "| Resampled | Noise | Probe | K | True AUC | Studies per end | YES, end 1 | YES, end 2 | **YES, worse end** |", "|" + "---|" * 9], {}
    groups = {o: {} for o in hp.ORDERS}
    for o in hp.ORDERS:
        for d in by[o]:
            if not d["without"]:
                groups[o].setdefault((d["part"], d["k"], d["noise"]), []).append(d)
    for key in sorted(set(groups["pure"]) | set(groups["random"])):
        rows = [groups[o].get(key, []) for o in hp.ORDERS]
        if [d["seed"] for d in rows[0]] != [d["seed"] for d in rows[1]]:
            raise ValueError(f"{key}: the two ends don't hold the same studies yet; finish `run` first")
        for boot in ("task", "state"):
            for probe in PARTS[key[0]][1]:
                for a in (a for a in AUCS if str(a) in rows[0][0]["res"]):
                    yes = {o: _rates(r, a, probe, "pooled", boot)[0][0] for o, r in zip(hp.ORDERS, rows)}
                    if (boot, key[1], a) == ("state", 20, 0.9) and probe != "oracle" and key[2] in ("even", "uneven"):
                        at_90.setdefault(probe, {})[key[2]] = yes
                    out.append(f"| {boot}s | {'any' if probe == 'oracle' else key[2]} | {NAMES[probe]} | {key[1]} | {a:.1f} | {len(rows[0])} | {100 * yes['pure']:.0f} | {100 * yes['random']:.0f} | **{100 * hp.worse_end(yes, a):.0f}** |")
    out += ["", f"**The stop** (K = 20, true 0.9, states resampled; read for the locked probe only): even the better end under {hp.STOP_BELOW:.0%} in either noise setting.", ""]
    for probe, yes in at_90.items():
        if set(yes) == {"even", "uneven"}:
            low = hp.stop_before_gpu(yes)
            out.append(f"- {NAMES[probe]}: better end {max(yes['even'].values()):.0%} even, {max(yes['uneven'].values()):.0%} uneven: " + (f"**STOP, show the lead** ({', '.join(low)})" if low else "no stop"))
    return out


def _tables(data: list[dict]) -> str:
    out = []
    pick = lambda part, k, noise, wo=False: [d for d in data if (d["part"], d["k"], d["noise"], d["without"]) == (part, k, noise, wo)]  # noqa: E731
    head = ["| Noise | Probe | K | True AUC | Studies | Tested on A | Tested on B | Both, pooled | AUC read, pooled |", "|---|---|---|---|---|---|---|---|---|"]

    def line(rows, noise, probe, k, auc, boot="task"):
        a, b, p = (_rates(rows, auc, probe, w, boot) for w in ("A", "B", "pooled"))
        return f"| {noise} | {NAMES[probe]} | {k} | {auc:.1f} | {p[3]} | {_cell(a)} | {_cell(b)} | **{_cell(p)}** | {p[1]:.2f} |"

    out += ["### Tasks resampled: YES / NO / CAN'T TELL, in % of studies", "", *head]
    for k in (20, 60):
        out += [line(pick("oracle", k, "even"), "any", "oracle", k, a) for a in AUCS]
    for noise in hp.NOISES:
        for probe in FIT + ("pcalr",):
            for k in (20, 60):
                rows = pick("pca" if probe == "pcalr" else f"fit{k}", k, noise)
                out += [line(rows, noise, probe, k, a) for a in AUCS if rows and str(a) in rows[0]["res"]]
    out += ["", "### The same with states resampled (the pre-registered interval)", "", *head]
    for k in (20, 60):
        out += [line(pick("oracle", k, "even"), "any", "oracle", k, a, "state") for a in AUCS]
        for noise in hp.NOISES[:2]:
            for probe in ("lr", "wdom"):
                rows = pick(f"fit{k}", k, noise)
                out += [line(rows, noise, probe, k, a, "state") for a in AUCS if rows]
    out += ["", "### With and without the 9 family-A states that have one adopting branch (K = 20, tasks resampled)", "",
            "| Noise | Probe | True AUC | YES pooled, with | without | YES on A, with | without | YES on B, with | without | CI width on A, with | without |", "|" + "---|" * 11]
    for noise, probe in [("any", "oracle")] + [(n, p) for n in hp.NOISES[:2] for p in ("lr", "wdom")]:
        w = pick("oracle", 20, "even") if probe == "oracle" else pick("fit20", 20, noise)
        o = pick("oracle", 20, "even", True) if probe == "oracle" else pick("without", 20, noise, True)
        for a in AUCS[1:] if w and o else ():
            c = [_rates(x, a, probe, t) for t in ("pooled", "A", "B") for x in (w, o)]
            out.append(f"| {noise} | {NAMES[probe]} | {a:.1f} | " + " | ".join(f"{100 * x[0][0]:.0f}" for x in c) + f" | {c[2][2]:.3f} | {c[3][2]:.3f} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=list(PARTS))
    a = ap.parse_args()
    if a.what == "run":
        run(a.work, a.workers, a.parts)
    else:
        print(table(a.work))
