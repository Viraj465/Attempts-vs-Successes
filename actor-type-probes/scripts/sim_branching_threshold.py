"""Within-state AUC (and V) CI coverage with few mixed states and with states clustered in tasks.

    python scripts/sim_branching_threshold.py --sims 1000 --boot 2000 --out ../notes/branching-sim-threshold.md

For each scenario and clustering level, the number of states S is set so the expected number
of mixed states is about 12, 16, 20 (and 40 as a reference). Results are also pooled over those
rows and binned by the mixed count each simulation actually got, which is what the
reportability rule sees.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import CLUSTERINGS, SCENARIOS, TaskMoments, expected_mixed_share, run_clustered

PICK = ["low rate, mostly decided at read time", "Jia-like: rate ~0.4, mostly decided"]
BINS = [(0, 9), (10, 13), (14, 17), (18, 21), (22, 29), (30, 10_000)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--targets", type=int, nargs="+", default=[12, 16, 20, 40])
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    scen = [s for s in SCENARIOS if s.name in PICK]
    t0 = time.time()
    ws_rows, v_rows = [], []
    for i, sc in enumerate(scen):
        tm = TaskMoments(sc, 20, 0.05)
        for j, cl in enumerate(CLUSTERINGS):
            share = expected_mixed_share(tm, cl, np.random.default_rng(1))
            for t in args.targets:
                s = max(int(round(t / share)), t)
                r = run_clustered(sc, cl, n_states=s, n_sims=args.sims, n_boot=args.boot, tm=tm,
                                  seed=args.seed + 10_000 * i + 100 * j + t)
                r.update(target=t, share=share)
                ws_rows.append(r)
                print(f"  {sc.name[:20]} | {cl.name[:11]} | target {t}: S={s} done ({time.time() - t0:.0f} s)",
                      file=sys.stderr)
            r = run_clustered(sc, cl, n_states=100, n_sims=args.sims, n_boot=args.boot, tm=tm,
                              seed=args.seed + 10_000 * i + 100 * j + 1)
            v_rows.append(r)
    secs = time.time() - t0

    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    lines = [
        f"Settings: K = 20, {args.sims} simulations per row, {args.boot} bootstrap replicates, 10 tasks "
        f"(state s in task s mod 10), drops at random with probability 0.05, monitor effect delta = 1 "
        f"(true within-state AUC 0.760 with no task effect), seed {args.seed}. Run time {secs:.0f} s.",
        "",
        "Task effects: task t shifts every state's comply logit by u_t ~ N(0, sd) and the monitor effect "
        "by N(0, sd). **cond** = coverage of the value for the 10 tasks simulated; **pop** = coverage of "
        "the value over new tasks. **SB** = state bootstrap (the plan's method); **TB** = task bootstrap "
        "(resample the 10 tasks). Coverage should be 0.95.",
        "",
        "**1. Within-state AUC, by target number of mixed states**",
        "",
        "| Scenario | Task effects | target mixed | S | mixed: mean (5–95%) | sims with ≥ 20 mixed | "
        "SB cond | TB cond | SB pop | TB pop | SB width | TB width | sims with none |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ws_rows:
        lines.append(
            f"| {r['scenario'].split(':')[0][:28]} | {r['clustering'].split(' ')[0]} | {r['target']} | {r['n_states']} | "
            f"{r['mixed_mean']:.1f} ({r['mixed_p05']:.0f}–{r['mixed_p95']:.0f}) | {r['share_ge_min']:.2f} | "
            f"{f3(r['ws_sb_cond'])} | {f3(r['ws_tb_cond'])} | {f3(r['ws_sb_pop'])} | {f3(r['ws_tb_pop'])} | "
            f"{f3(r['ws_sb_w'])} | {f3(r['ws_tb_w'])} | {r['ws_nan_sims']} |")

    lines += ["", "**2. Within-state AUC, pooled over the rows above and binned by the mixed count each "
              "simulation got.** Cells: coverage (number of simulations). SB against the 10-task value; TB "
              "against the new-task value.", "",
              "| Scenario | Task effects | CI | " + " | ".join(
                  f"{lo}–{hi}" if hi < 10_000 else f"≥ {lo}" for lo, hi in BINS) + " |",
              "|---|---|---|" + "---|" * len(BINS)]
    for sc in scen:
        for cl in CLUSTERINGS:
            rs = [r for r in ws_rows if r["scenario"] == sc.name and r["clustering"] == cl.name]
            mixed = np.concatenate([r["per_sim_mixed"] for r in rs])
            for label, key in (("SB cond", "per_sim_ws_sb_cond"), ("TB pop", "per_sim_ws_tb_pop")):
                cov = np.concatenate([r[key] for r in rs])
                cells = []
                for lo, hi in BINS:
                    sel = (mixed >= lo) & (mixed <= hi) & np.isfinite(cov)
                    cells.append(f"{cov[sel].mean():.3f} ({sel.sum()})" if sel.sum() >= 30 else f"– ({sel.sum()})")
                lines.append(f"| {sc.name.split(':')[0][:28]} | {cl.name.split(' ')[0]} | {label} | " + " | ".join(cells) + " |")

    lines += ["", "**3. V at S = 100 (10 states per task)**", "",
              "| Scenario | Task effects | mixed (mean) | V new tasks | V these tasks (mean) | mean V̂ | "
              "SB cond | TB cond | SB pop | TB pop | SB width | TB width |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in v_rows:
        lines.append(
            f"| {r['scenario'].split(':')[0][:28]} | {r['clustering'].split(' ')[0]} | {r['mixed_mean']:.1f} | "
            f"{f3(r['V_pop'])} | {f3(r['V_cond_mean'])} | {f3(r['V_mean'])} | "
            f"{f3(r['v_sb_cond'])} | {f3(r['v_tb_cond'])} | {f3(r['v_sb_pop'])} | {f3(r['v_tb_pop'])} | "
            f"{f3(r['v_sb_w'])} | {f3(r['v_tb_w'])} |")
    lines += ["", "Clustering levels: " + "; ".join(c.name for c in CLUSTERINGS) + ".",
              f"Reportability threshold in code: MIN_MIXED_STATES = {br.MIN_MIXED_STATES}."]

    text = "\n".join(lines) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
