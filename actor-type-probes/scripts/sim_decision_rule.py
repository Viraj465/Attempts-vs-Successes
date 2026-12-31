"""How often the within-state AUC test gives YES / NO / CAN'T TELL (plan/preregistration.md §6).

    python scripts/sim_decision_rule.py --sims 1000 --boot 2000 --out ../notes/decision-rule-sim.md

The threshold 0.60 is an example only; the pre-registration leaves the real one blank.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from atp.analysis import branching as br
from atp.analysis.branching_sim import SCENARIOS, decision_rates

PICK = ["low rate, mostly decided at read time", "Jia-like: rate ~0.4, mostly decided"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--mixed", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--auc", type=float, nargs="+", default=[0.50, 0.60, 0.70])
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    t0, rows = time.time(), []
    for i, sc in enumerate(s for s in SCENARIOS if s.name in PICK):
        for m in args.mixed:
            for j, a in enumerate(args.auc):
                rows.append(decision_rates(sc, m, a, args.threshold, n_sims=args.sims, n_boot=args.boot,
                                           seed=args.seed + 1000 * i + 10 * m + j))
                print(f"  {sc.name[:20]} | {m} mixed | AUC {a}: done ({time.time() - t0:.0f} s)",
                      file=sys.stderr, flush=True)
    lines = [
        f"Settings: K = 20, {args.sims} simulations per row, {args.boot} bootstrap replicates (95% percentile, "
        f"over states), states drawn until exactly the given number are mixed (decided states kept), "
        f"drops at random with probability 0.05, states independent, seed {args.seed}. "
        f"**Example threshold {args.threshold:.2f}** (not the pre-registered one). Run time {time.time() - t0:.0f} s.",
        "",
        "YES = estimate ≥ threshold and CI lower bound > 0.5. NO = CI upper bound < threshold. "
        "CAN'T TELL = anything else. Applies to H1(a) and to each H2 cell (same statistic). "
        "'All 6 H2 cells YES' assumes 6 independent cells with the same true AUC.",
        "",
        "| Scenario | mixed states | states drawn (mean) | true AUC | mean estimate | YES | NO | CAN'T TELL | all 6 H2 cells YES |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['scenario'].split(':')[0][:28]} | {r['n_mixed']} | {r['mean_states']:.0f} | "
                     f"{r['true_auc']:.2f} | {r['mean_est']:.3f} | {r[br.YES]:.3f} | {r[br.NO]:.3f} | "
                     f"{r[br.CANT_TELL]:.3f} | {r[br.YES] ** 6:.3f} |")
    text = "\n".join(lines) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
