"""Run the plan §5.5 simulation for every scenario and print (or write) a Markdown report.

    python scripts/sim_branching.py --sims 1000 --boot 2000 --out ../notes/branching-sim.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from atp.analysis.branching_sim import SCENARIOS, run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--states", type=int, nargs="+", default=[100, 50])
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = []
    t0 = time.time()
    for n_states in args.states:
        for j, sc in enumerate(SCENARIOS):
            rows.append(run(sc, n_states=n_states, k_branches=args.k, n_sims=args.sims, n_boot=args.boot,
                            seed=args.seed + 1000 * j + n_states))
    secs = time.time() - t0

    lines = [
        f"Settings: K = {args.k}, {args.sims} simulations per row, {args.boot} bootstrap replicates, "
        f"branches dropped at random with probability 0.05, seed {args.seed}. Run time {secs:.0f} s.",
        "",
        "**V (read-time share)**",
        "",
        "| Scenario | S | true ȳ | true V | mean V̂ | bias | SD | naive bias | 95% CI coverage | mean CI width | sims with V undefined |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['n_states']} | {r['ybar_true']:.3f} | {r['V_true']:.3f} | "
                     f"{r['V_mean']:.3f} | {r['V_bias']:+.4f} | {r['V_sd']:.3f} | {r['V_naive_bias']:+.4f} | "
                     f"{r['V_coverage']:.3f} | {r['V_ci_width']:.3f} | {r['V_nan_sims']} |")
    lines += ["", "**Mixed states and read-time ceiling**", "",
              "| Scenario | S | mean mixed share | expected | mean LOO ceiling | mean AUC of true p (same branches) |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['n_states']} | {r['mixed_mean']:.3f} | {r['mixed_expected']:.3f} | "
                     f"{r['ceiling_mean']:.3f} | {r['truep_auc_mean']:.3f} |")
    lines += ["", "**Within-state AUC (synthetic monitor, true value Φ(1/√2) = "
              f"{rows[0]['ws_true']:.3f}) and sanity monitors**", "",
              "| Scenario | S | mean | bias | 95% CI coverage | mean CI width | sims with no mixed state | "
              "state-only = 0.5 | oracle = 1 | LOO = 0 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "–" if b is None else ("always" if b else "**NO**")  # noqa: E731
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['n_states']} | {r['ws_mean']:.3f} | {r['ws_bias']:+.4f} | "
                     f"{r['ws_coverage']:.3f} | {r['ws_ci_width']:.3f} | {r['ws_nan_sims']} | "
                     f"{yn(r['state_only_always_half'])} | {yn(r['oracle_always_one'])} | {yn(r['loo_always_zero'])} |")
    text = "\n".join(lines) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
