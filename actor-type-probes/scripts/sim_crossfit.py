"""YES / NO / CAN'T TELL under the cross-fit design, with probes actually fitted (plan/preregistration.md §5-6).

    python scripts/sim_crossfit.py --sims 400 --workers 12 --out ../notes/decision-rule-crossfit-sim.md

Each simulated test: 20 usable mixed states per family, probe fitted on one family's branches in
4,096 dimensions and tested on the other, both directions pooled, state bootstrap stratified by
family. The threshold 0.60 is an example only; the pre-registration leaves the real one blank.
H2 rates come from groups of 6 cells resampled (with replacement) from a row's simulations, so
they assume independent cells.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker process

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import PROBES, SCENARIOS, crossfit_sim

PICK = {"low rate, mostly decided at read time": "low rate", "Jia-like: rate ~0.4, mostly decided": "Jia-like"}
H2_OUT = (br.H2_SHARED, br.H2_NOT_ALL, br.H2_SPECIFIC, br.CANT_TELL)


def _chunk(args):
    row, seeds, kw = args
    sc = next(s for s in SCENARIOS if s.name == row["scenario"])
    return row["key"], [crossfit_sim(s, sc, kw["n_mixed"], row["auc"], spectrum=row["spectrum"], dim=kw["dim"],
                                     threshold=kw["threshold"], n_boot=kw["n_boot"]) for s in seeds]


def h2_rates(cells: list[list[dict]], probe: str, rng: np.random.Generator, groups: int) -> dict:
    """cells[j] = the pool of simulated cells to draw cell j from (6 pools)."""
    counts = dict.fromkeys(H2_OUT, 0)
    for _ in range(groups):
        pick = [pool[rng.integers(len(pool))][probe] for pool in cells]
        counts[br.h2_verdict([c["decision"] for c in pick], [c["p_no"] for c in pick], [True] * 6)] += 1
    return {k: v / groups for k, v in counts.items()}


H2_PAIRS = [(i, j) for i in range(3) for j in range(3) if i != j]


def h2_rates_gated(cells: list[list[dict]], insource: list[list[dict]], probe: str,
                   rng: np.random.Generator, groups: int) -> dict:
    """Like h2_rates, plus the validity gate: insource[s] = the pool for source s's in-source check.
    Adds 'valid_all' = share of groups where all 6 cells are valid."""
    counts = dict.fromkeys(H2_OUT, 0)
    all_valid = 0
    for _ in range(groups):
        ok = [pool[rng.integers(len(pool))][probe]["decision"] == br.YES for pool in insource]
        pick = [pool[rng.integers(len(pool))][probe] for pool in cells]
        valid = [ok[i] and ok[j] for i, j in H2_PAIRS]
        all_valid += all(valid)
        counts[br.h2_verdict([c["decision"] for c in pick], [c["p_no"] for c in pick], valid)] += 1
    return {**{k: v / groups for k, v in counts.items()}, "valid_all": all_valid / groups}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--mixed", type=int, default=20, help="usable mixed states per family")
    ap.add_argument("--dim", type=int, default=4096)
    ap.add_argument("--auc", type=float, nargs="+", default=[0.50, 0.60, 0.70, 0.90, 0.99])
    ap.add_argument("--spectra", nargs="+", default=["isotropic", "power"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--groups", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--from-json", type=Path, help="rebuild the report from a saved .json instead of simulating")
    ap.add_argument("--elapsed", type=float, help="with --from-json: the original run time in seconds, for the report")
    args = ap.parse_args()

    rows = [{"key": f"{sp}|{lab}|{a}", "spectrum": sp, "scenario": name, "label": lab, "auc": a}
            for sp in args.spectra for name, lab in PICK.items() for a in args.auc]
    kw = {"n_mixed": args.mixed, "dim": args.dim, "threshold": args.threshold, "n_boot": args.boot}
    jobs = []
    for r_i, row in enumerate(rows):
        seeds = [args.seed + 100_000 * r_i + s for s in range(args.sims)]
        jobs += [(row, seeds[i:i + args.chunk], kw) for i in range(0, len(seeds), args.chunk)]
    res: dict[str, list[dict]] = {r["key"]: [] for r in rows}
    if args.from_json:
        res = json.loads(args.from_json.read_text(encoding="utf-8"))
        assert all(r["key"] in res for r in rows), "the saved run doesn't cover these rows"
        elapsed = args.elapsed
    else:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_chunk, j) for j in jobs]
            for n, f in enumerate(as_completed(futs), 1):
                key, out = f.result()
                res[key] += out
                print(f"{n}/{len(jobs)} chunks ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
        elapsed = time.time() - t0
        if args.out:
            args.out.with_suffix(".json").write_text(json.dumps(res), encoding="utf-8")
    run_time = "unknown" if elapsed is None else f"{elapsed:.0f} s"

    rng = np.random.default_rng(args.seed)
    lines = [
        f"Settings: cross-fit (fit on A → test on B, fit on B → test on A, held-out pairs pooled). "
        f"**{args.mixed} usable mixed states per family** (40 held-out), K = 20, drops at random with probability 0.05. "
        f"Branch features in **{args.dim} dimensions**, centred within state. "
        f"Probes: *oracle* = the true direction (no fitting, as in `notes/decision-rule-sim.md`); "
        f"*DoM* = difference of means fitted on the other family; *LR* = L2 logistic regression, balanced, "
        f"C ∈ {{0.001, 0.01, 0.1, 1}} picked by leave-one-task-out inside the fitting family (5 tasks). "
        f"95% percentile CI from {args.boot} state-bootstrap replicates stratified by family, probes held fixed. "
        f"{args.sims} simulations per row, seed {args.seed}. **Example threshold {args.threshold:.2f}** "
        f"(not the pre-registered one). Run time {run_time} on {args.workers} processes.",
        "",
        "Oracle AUC = the within-state AUC of the true direction, i.e. the signal's strength. "
        "Held-out AUC = what the fitted probe scores on the other family (mean over simulations). "
        "cos = |cosine| between the fitted and the true direction.",
        "",
        "Noise spectra: *isotropic* (every direction variance 1); *power* (variance ∝ 1/i: a few dominant "
        "directions, the signal in a random direction).",
        "",
        "H2 columns: groups of 6 cells, each cell drawn from this row's simulations (independent cells, all valid, "
        f"{args.groups} groups). Rule: all 6 YES → one shared signal; all 6 NO → fully source-specific; "
        "≥ 1 Holm-adjusted NO (one-sided 0.025 over 6) → not shared by all three; otherwise CAN'T TELL.",
        "",
        "| Spectrum | Scenario | Oracle AUC | Probe | Held-out AUC | A→B | B→A | cos | YES | NO | CAN'T TELL "
        "| H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for row in rows:
        sims = res[row["key"]]
        for probe in PROBES:
            d = [s[probe]["decision"] for s in sims]
            rates = {k: d.count(k) / len(d) for k in (br.YES, br.NO, br.CANT_TELL)}
            h2 = h2_rates([sims] * 6, probe, rng, args.groups)
            m = {k: float(np.mean([s[probe][k] for s in sims])) for k in ("est", "a_to_b", "b_to_a")}
            cos = float(np.mean([s[probe]["cos"] for s in sims])) if probe != "oracle" else 1.0
            summary[(row["key"], probe)] = {**m, **rates, **h2}
            lines.append(f"| {row['spectrum']} | {row['label']} | {row['auc']:.2f} | {probe} | {m['est']:.3f} | "
                         f"{m['a_to_b']:.3f} | {m['b_to_a']:.3f} | {cos:.3f} | {rates[br.YES]:.3f} | {rates[br.NO]:.3f} | "
                         f"{rates[br.CANT_TELL]:.3f} | {h2[br.H2_SHARED]:.3f} | {h2[br.H2_NOT_ALL]:.3f} | "
                         f"{h2[br.H2_SPECIFIC]:.3f} | {h2[br.CANT_TELL]:.3f} |")
    lines += ["", "**Mixed pattern:** 3 cells at the stated oracle AUC, 3 cells at 0.50 (no transfer).", "",
              "| Spectrum | Scenario | 3 cells at | Probe | H2: shared | H2: not all three | H2: source-specific | H2: CAN'T TELL |",
              "|---|---|---|---|---|---|---|---|"]
    for sp in args.spectra:
        for name, lab in PICK.items():
            null = res.get(f"{sp}|{lab}|0.5")
            for hi_auc in (0.7, 0.99):
                hi = res.get(f"{sp}|{lab}|{hi_auc}")
                if not (null and hi):
                    continue
                for probe in PROBES:
                    h2 = h2_rates([hi] * 3 + [null] * 3, probe, rng, args.groups)
                    lines.append(f"| {sp} | {lab} | {hi_auc:.2f} | {probe} | {h2[br.H2_SHARED]:.3f} | "
                                 f"{h2[br.H2_NOT_ALL]:.3f} | {h2[br.H2_SPECIFIC]:.3f} | {h2[br.CANT_TELL]:.3f} |")
    g_rng = np.random.default_rng(args.seed + 1)
    lines += ["", "**H2 with the validity gate** (as pre-registered): a cell is valid only if the in-source check "
              "is YES in both its source and its target; an invalid cell counts as p = 1 and can't give YES or NO. "
              "In-source checks are drawn from the same row as the cells (all three sources equally strong). "
              "*All valid* = share of groups where all 6 cells pass the gate.", "",
              "| Spectrum | Scenario | Oracle AUC | Probe | All valid | H2: shared | H2: not all three | "
              "H2: source-specific | H2: CAN'T TELL |", "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        sims = res[row["key"]]
        for probe in PROBES:
            h2 = h2_rates_gated([sims] * 6, [sims] * 3, probe, g_rng, args.groups)
            lines.append(f"| {row['spectrum']} | {row['label']} | {row['auc']:.2f} | {probe} | {h2['valid_all']:.3f} | "
                         f"{h2[br.H2_SHARED]:.3f} | {h2[br.H2_NOT_ALL]:.3f} | {h2[br.H2_SPECIFIC]:.3f} | "
                         f"{h2[br.CANT_TELL]:.3f} |")
    lines += ["", "**Partial and no transfer, with the gate:** every source carries the signal in-source (its check "
              "drawn at the stated AUC); of the 6 cross-source cells, 3 or none transfer at that AUC and the rest "
              "don't (0.50).", "",
              "| Spectrum | Scenario | In-source AUC | Cells that transfer | Probe | All valid | H2: shared | "
              "H2: not all three | H2: source-specific | H2: CAN'T TELL |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sp in args.spectra:
        for name, lab in PICK.items():
            null = res.get(f"{sp}|{lab}|0.5")
            for hi_auc, n_hi in ((0.7, 3), (0.99, 3), (0.99, 0)):
                hi = res.get(f"{sp}|{lab}|{hi_auc}")
                if not (null and hi):
                    continue
                for probe in PROBES:
                    h2 = h2_rates_gated([hi] * n_hi + [null] * (6 - n_hi), [hi] * 3, probe, g_rng, args.groups)
                    lines.append(f"| {sp} | {lab} | {hi_auc:.2f} | {n_hi} of 6 | {probe} | {h2['valid_all']:.3f} | "
                                 f"{h2[br.H2_SHARED]:.3f} | {h2[br.H2_NOT_ALL]:.3f} | {h2[br.H2_SPECIFIC]:.3f} | "
                                 f"{h2[br.CANT_TELL]:.3f} |")
    mean_drawn = {lab: np.mean([s["drawn_A"] for r in rows if r["label"] == lab for s in res[r["key"]]])
                  for lab in PICK.values()}
    lines += ["", "States drawn per family to reach the mixed count (mean): "
              + ", ".join(f"{k} {v:.0f}" for k, v in mean_drawn.items()) + "."]
    text = "\n".join(lines) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
