"""The probe choice of §5.5 on the saved activations of the pilot states. CPU, no labels, writes no lock.

    python scripts/choose_probe.py <folder with the pilot's .npz files> --read-point J --runs <branch records .jsonl> ... --out result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atp.analysis.branching_sim import PROBE_LIST  # noqa: E402
from atp.analysis.probe_choice import choose_probe, load_pilot  # noqa: E402
from atp.io import read_jsonl  # noqa: E402

NAMES = {"lr": "L2 LR", "dom": "DoM", "wdom": "whitened DoM", "pcalr": "PCA + LR"}
EXPECTED = 30


def show(r: dict) -> str:
    out = [f"Family {f}: {v['states']} states ({v['states_that_pass']} with at least half of the branch pairs different), {v['branches']} branches, {v['tasks']} tasks; {v['by_batch']}" for f, v in r["rests_on"].items()]
    for a in (0.90, 0.70):
        t = r["table"][a]
        layers = list(t["lr"]["rate_per_layer"])
        out += ["", f"Planted at {a:.2f}" + (" (decides)" if a == 0.90 else " (information only)") + f"; really {r['auc_along_the_planted_direction'][a]:.2f} along its direction, because branches repeat", "",
                "| Probe | Found | Rate | " + " | ".join(f"Rate, layer {n}" for n in layers) + " | Mean held-out AUC | Right layer picked | Mean cos | " + " | ".join(f"cos, layer {n}" for n in layers) + " |",
                "|" + "---|" * (6 + 2 * len(layers))]
        out += [f"| {NAMES[p]} | {v['found']} of {v['of']} | {v['rate']:.2f} | " + " | ".join(f"{v['rate_per_layer'][n]:.1f}" for n in layers)
                + f" | {v['mean_auc']:.3f} | {v['right_layer']:.2f} | {v['cos']:.3f} | " + " | ".join(f"{v['cos_per_layer'][n]:.3f}" for n in layers) + " |" for p, v in t.items()]
    out += ["", f"Detection probe by the rule: {NAMES[r['detection_probe']]}" + (f" (tie: {', '.join(NAMES[p] for p in r['tied_at_the_top'])}; the list order decides)" if r["tied_at_the_top"] else ""),
            f"Intervention direction by the rule: {NAMES[r['intervention_direction']]}", "", "The chosen probe against the others, planted at 0.90:"]
    out += [f"  {NAMES[p]}: {v['only_the_chosen']} found only by the chosen one, {v['only_this_one']} only by this one, sign test p = {v['p']}" for p, v in r["separation"].items()]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--read-point", type=int, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    files = sorted(args.folder.rglob("*.npz"))
    if len(files) != EXPECTED:
        sys.exit(f"STOPPED: {len(files)} files, expected the {EXPECTED} pilot states")
    res = choose_probe(load_pilot(files, (r for f in args.runs for r in read_jsonl(f)), args.read_point), PROBE_LIST)
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(show(res))
