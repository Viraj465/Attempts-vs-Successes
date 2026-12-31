"""Probe choice, planted-signal control and deeper branching (plan/preregistration.md §6, §10 items 18-19).

    python scripts/sim_probe_choice.py --out ../notes/probe-choice-sim.md

Each simulated study: 20 usable mixed states per family (mixed among their first 20 branches,
chosen from labels only), 60 branches drawn per state; the probe tests use the first K = 20, 40
or 60. Four probes from the fixed list (L2 logistic regression, difference of means, whitened
difference of means, PCA + logistic regression), each tuned by leave-one-task-out inside the
fitting family, cross-fitted A -> B and B -> A. In the first --plant-studies studies of each row,
the planted-signal control: --n-plant random directions planted at within-state AUC 0.70 against
labels permuted within state, each refitted and tested the same way; detection = YES.
The threshold 0.60 and the required detection rates are examples: the pre-registration leaves them blank.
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
from atp.analysis.branching_sim import PROBE_LIST, SCENARIOS, probe_study_sim

NAMES = {"lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
EXAMPLE_RATES = (0.5, 0.8)

GEN_PER_BRANCH = {"t6": 0.20 / 20, "operator": 0.20 / 20, "own": 0.25 / 20}
CAPTURE_PER_BRANCH = 0.10 / 20
MIXED_STATES_PER_SOURCE = 40


def _job(args):
    key, seed, kw = args
    return key, seed, probe_study_sim(seed, **kw)


def added_units(k: int, sources=("t6", "operator", "own"), bridge: bool = False) -> dict:
    extra = k - 20
    per = {s: MIXED_STATES_PER_SOURCE * extra * (GEN_PER_BRANCH[s] + CAPTURE_PER_BRANCH) for s in sources}
    if bridge:
        per["operator (pressure, bridge)"] = MIXED_STATES_PER_SOURCE * extra * (GEN_PER_BRANCH["operator"] + CAPTURE_PER_BRANCH)
    return per


def final_decision(dec: str, rate: float, required: float) -> str:
    """The planted-signal rule: a NO stands only if the planted 0.70 signal was detected often enough."""
    return br.CANT_TELL if dec == br.NO and rate < required else dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--plant-studies", type=int, default=30)
    ap.add_argument("--n-plant", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--auc", type=float, nargs="+", default=[0.50, 0.70, 0.90, 0.99])
    ap.add_argument("--spectra", nargs="+", default=["isotropic", "power"])
    ap.add_argument("--k", type=int, nargs="+", default=[20, 40, 60])
    ap.add_argument("--dim", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--from-json", type=Path)
    ap.add_argument("--progress", type=Path)
    args = ap.parse_args()

    sc = next(s for s in SCENARIOS if s.name.startswith("Jia-like"))
    rows = [{"key": f"{sp}|{a}", "spectrum": sp, "auc": a} for sp in args.spectra for a in args.auc]
    t0 = time.time()
    if args.from_json:
        res = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        jobs = []
        for r_i, row in enumerate(rows):
            for s in range(args.sims):
                kw = {"sc": sc, "n_mixed": 20, "oracle_auc": row["auc"], "dim": args.dim, "spectrum": row["spectrum"],
                      "threshold": args.threshold, "n_boot": args.boot, "k_list": tuple(args.k),
                      "n_plant": args.n_plant if s < args.plant_studies else 0}
                jobs.append((row["key"], args.seed + 100_000 * r_i + s, kw))
        jobs.sort(key=lambda j: -j[2]["n_plant"])
        res = {r["key"]: [] for r in rows}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for n, f in enumerate(as_completed(futs), 1):
                key, seed, out = f.result()
                res[key].append({"seed": seed, **{str(k): v for k, v in out.items()}})
                if args.progress:
                    with open(args.progress, "a", encoding="utf-8") as fh:
                        fh.write(f"{n}/{len(jobs)} studies ({time.time() - t0:.0f} s)\n")
        args.out.with_suffix(".json").write_text(json.dumps(res), encoding="utf-8")
    elapsed = time.time() - t0
    ks = [str(k) for k in args.k]

    L = [f"Settings: Jia-like mixing, **20 usable mixed states per family** (chosen as mixed from their first 20 "
         f"branches, labels only), branches K = {', '.join(ks)} per state for the probe tests, features in "
         f"{args.dim} dimensions centred within state, cross-fitted A → B and B → A. Probes from the fixed list, "
         "each tuned by leave-one-task-out inside the fitting family: L2 LR (C ∈ {0.01, 1}), DoM, whitened DoM "
         "(shrinkage γ ∈ {0.9, 0.5, 0.1, 0.01} toward a scaled identity), PCA + LR (10, 30 or 100 components). "
         f"{args.boot} stratified state-bootstrap replicates. **Example threshold {args.threshold:.2f}.** "
         f"{args.sims} studies per row; in {args.plant_studies} of them, the planted-signal control with "
         f"{args.n_plant} random directions at within-state AUC 0.70 (labels permuted within state; detection = YES). "
         f"Seed {args.seed}. Run time {elapsed:.0f} s.", "",
         "## 1. The real signal: YES / NO / CAN'T TELL by probe and K", "",
         "Held-out AUC = mean pooled cross-fit within-state AUC; cos = |cosine| of the fitted direction with the true one.", "",
         "| Spectrum | True AUC | K | Probe | Held-out AUC | cos | YES | NO | CAN'T TELL |",
         "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        sims = res[row["key"]]
        for k in ks:
            for p in PROBE_LIST:
                r = [s[k][p] for s in sims]
                d = [x["decision"] for x in r]
                L.append(f"| {row['spectrum']} | {row['auc']:.2f} | {k} | {NAMES[p]} | {np.mean([x['est'] for x in r]):.3f} | "
                         f"{np.mean([x['cos'] for x in r]):.3f} | {d.count(br.YES) / len(d):.2f} | {d.count(br.NO) / len(d):.2f} | "
                         f"{d.count(br.CANT_TELL) / len(d):.2f} |")
    L += ["", "## 2. Planted-signal control: how often a planted 0.70 direction is detected", "",
          "Detection rate = share of the plantings that give YES; one rate per study, averaged over the planted "
          "studies of every true-AUC row (the planted direction is independent of the real one). "
          "cos = |cosine| of the refitted direction with the planted one (what an intervention would use). "
          "Share ≥ r = share of studies whose rate reaches r (examples; the required rate is blank).", "",
          "| Spectrum | K | Probe | Mean detection rate | Share ≥ 0.5 | Share ≥ 0.8 | Planted cos |",
          "|---|---|---|---|---|---|---|"]
    for sp in args.spectra:
        for k in ks:
            for p in PROBE_LIST:
                r = [s[k][p] for row in rows if row["spectrum"] == sp for s in res[row["key"]] if "plant_rate" in s[k][p]]
                rates = np.array([x["plant_rate"] for x in r])
                L.append(f"| {sp} | {k} | {NAMES[p]} | {rates.mean():.2f} | {np.mean(rates >= 0.5):.2f} | "
                         f"{np.mean(rates >= 0.8):.2f} | {np.mean([x['plant_cos'] for x in r]):.3f} |")
    L += ["", "## 3. With the planted-signal rule: a NO stands only if the study's detection rate reaches the required rate", "",
          f"Same studies (the {args.plant_studies} planted ones per row), each probe's own detection rate. "
          "Required rate 0.5 or 0.8: examples only. Cells: YES / NO / CAN'T TELL.", "",
          "| Spectrum | True AUC | K | Probe | Without the rule | Required 0.5 | Required 0.8 |",
          "|---|---|---|---|---|---|---|"]
    for row in rows:
        planted = [s for s in res[row["key"]] if "plant_rate" in s[ks[0]][PROBE_LIST[0]]]
        for k in ks:
            for p in PROBE_LIST:
                cells = []
                for req in (None,) + EXAMPLE_RATES:
                    d = [x[k][p]["decision"] if req is None else final_decision(x[k][p]["decision"], x[k][p]["plant_rate"], req)
                         for x in planted]
                    cells.append(f"{d.count(br.YES) / len(d):.2f} / {d.count(br.NO) / len(d):.2f} / {d.count(br.CANT_TELL) / len(d):.2f}")
                L.append(f"| {row['spectrum']} | {row['auc']:.2f} | {k} | {NAMES[p]} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Added units for deeper branching (not adopted)", "",
          "Extra branches on the usable mixed states only (20 per family × 2 families = 40 per source), "
          "generation 0.010 units per branch (own source 0.0125) plus capture 0.005 per branch "
          "(`plan/m3-method-repro.md` §8.2 assumptions). For probe tests only, never for V.", "",
          "| K | t6 | Operator | Own | Total, 3 sources | + bridge source |", "|---|---|---|---|---|---|"]
    for k in args.k:
        u = added_units(k)
        ub = added_units(k, bridge=True)
        L.append(f"| {k} | {u['t6']:.0f} | {u['operator']:.0f} | {u['own']:.0f} | {sum(u.values()):.0f} | "
                 f"{sum(ub.values()):.0f} |")
    drawn = [s["drawn_A"] for row in rows for s in res[row["key"]]]
    L += ["", f"States drawn per family to reach 20 mixed (mean): {np.mean(drawn):.0f}."]
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
