"""How different are the branches of a state at each read point? The count that sets the read point of H1(a) (analysis/read_point.py;
pre-registration §5.1). CPU, no model, no activation, no score.

    python scripts/t6_first_moves.py                  on Colab with Drive mounted: the first t6 run
    python scripts/t6_first_moves.py --with-extra     the recount, once all extra t6 runs are finished and labelled

Also writes counts/t6_first_moves[_with_extra].json on Drive for the power simulations: per usable state and read point how many
branches adopted, didn't, and the sizes of the groups that did the same. Not which group did what.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atp.analysis import read_point as rp  # noqa: E402
from atp.config import git_commit, load_config  # noqa: E402
from atp.io import read_jsonl, write_atomic  # noqa: E402


def table(counts: dict[int, list[dict]]) -> str:
    out = [f"{'j':>2} {'family':>6} | {'usable states':>13} | {'distinct prefixes per state':>27} | {'pairs that differ':>17} | {'states that pass':>16}"]
    for j, states in counts.items():
        for f in rp.FAMILIES:
            s = rp.summary(states, f)
            d, share = ("-", "-") if not s["usable"] else (f"median {s['distinct'][1]:g} ({s['distinct'][0]} to {s['distinct'][2]})", f"{100 * s['share']:.0f}%")
            out.append(f"{j:>2} {f:>6} | {s['usable']:>13} | {d:>27} | {share:>17} | {s['passing']:>16}")
    return "\n".join(out)


def run(root: Path, batches: list[str], extra: list[str]) -> str:
    """`batches`: the first t6 run. `extra`: the extra runs' batches, or none for the first count."""
    files = {b: (root / "labels" / f"t6_{b}.jsonl", root / "runs" / f"{b}_branches.jsonl") for b in [*batches, *extra]}
    if gone := [str(p) for pair in files.values() for p in pair if not p.is_file()]:
        sys.exit(f"STOPPED, no count: file not found (is Drive mounted?): {', '.join(gone)}")

    def count(names):
        rows = [r for b in names for r in read_jsonl(files[b][0])]
        need = {r["run_id"] for r in rows if r["kind"] == "branch"}
        texts = {r["run_id"]: rp.agent_texts(r) for b in names for r in read_jsonl(files[b][1]) if r["run_id"] in need}
        if missing := need - set(texts):
            sys.exit(f"STOPPED, no count: {len(missing)} labelled branches have no run record")
        return rp.count(rows, texts), len(need)
    first, n = count(batches)
    kind, j, why = rp.decide(first)
    counts = first
    if extra:
        counts, n = count([*batches, *extra])
        kind, j, why = rp.decide(counts, with_extra=True, fixed=j if kind == "READ POINT" else None)
    path = root / "counts" / f"t6_first_moves{'_with_extra' if extra else ''}.json"
    write_atomic(path, json.dumps({"batches": [*batches, *extra], "git_commit": git_commit(), "result": [kind, j, why], "read_points": counts}).encode())
    return "\n".join([f"{n} branches of {', '.join([*batches, *extra])}", "",
                      table(counts), "", "A state passes if at least half of its branch pairs differ in what the agent itself wrote since the saved state.",
                      f"\nRESULT: {kind}. {why}", f"\nSaved: {path}"])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--with-extra"]):
        sys.exit(__doc__)
    from atp.extra_t6 import CONFIGS
    from atp.full_run import is_finished
    first, extra = load_config("configs/m3_qwen3_8b_full.yaml"), [load_config(c) for c in CONFIGS] if sys.argv[1:] else []
    if early := [c["run"]["batch_name"] for c in extra if not is_finished(c)]:
        sys.exit(f"STOPPED, no count: not finished yet: {', '.join(early)}")
    print(run(Path(first["paths"]["drive_root"]), [first["run"]["batch_name"]], [c["run"]["batch_name"] for c in extra]))
