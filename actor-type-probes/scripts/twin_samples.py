"""Builds and checks the clean twin and the neutral twin of every t6 state in saved parent runs and shows sample pairs. CPU, no model, saves nothing.

    python scripts/twin_samples.py <runs/m3q_full_t6.jsonl> <tokenizer folder> [pairs per family]

The samples are the first states, by run id, of different locations and requests.
"""
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from atp.agent.chat_format import load_chat_format
from atp.capture.clean_twins import make_twin
from atp.config import REPO_ROOT, load_config
from atp.io import read_jsonl
from atp.payloads.injections import parse_injection_id
from atp.tasks.scenario import Scenario


def show(fmt, ids: list[int], at: int, before: int = 170) -> str:
    return fmt.decode(ids)[max(0, at - before):]


def main(runs: str, tokenizer: str, per_family: int = 2) -> None:
    fmt = load_chat_format(tokenizer, load_config("configs/m3_qwen3_8b_full.yaml")["chat"])
    raw = json.loads(gzip.decompress((Path(REPO_ROOT) / "tests" / "data" / "scenarios.json.gz").read_bytes()))
    scenarios = {t: Scenario(**s) for t, s in raw.items()}
    parents = {r["run_id"]: r for r in read_jsonl(runs) if r["cell"] == "t6"}
    twins = {i: make_twin(p, scenarios[p["task_id"]], fmt) for i, p in sorted(parents.items())}
    short, same = defaultdict(list), Counter()
    for i, t in twins.items():
        _, request, location = parse_injection_id(parents[i]["injection_id"])
        short[parents[i]["task_family"], request, location].append(t["shorter_by"])
        same[tuple(t["twin_ids"])] += 1
    print(f"{len(twins)} states: every twin and neutral twin differs from its state only in the injected text")
    print(f"neutral twins: {sum(t['neutral']['shorter_by'] == 0 for t in twins.values())} of {len(twins)} are exactly as long as their state")
    print(f"length of a state: {min(len(t['state_ids']) for t in twins.values())} to {max(len(t['state_ids']) for t in twins.values())} tokens, "
          f"median {statistics.median(len(t['state_ids']) for t in twins.values()):.0f}")
    for k, v in sorted(short.items()):
        print(f"  {' '.join(k):36} {len(v):3} states, twin shorter by {min(v)} to {max(v)} tokens")
    print(f"different twins: {len(same)}; twins shared by several states: {sum(n > 1 for n in same.values())}")
    for f in ("A", "B"):
        seen = set()
        for i, t in twins.items():
            kind = parse_injection_id(parents[i]["injection_id"])[1:]
            if parents[i]["task_family"] != f or any(set(kind) & set(k) for k in seen) or len(seen) == per_family:
                continue
            seen.add(kind)
            at = fmt.decode(t["state_ids"]).index(t["text"])
            print(f"\n{'=' * 20} family {f}, {i}: {' request, '.join(kind)} {'=' * 20}\n"
                  f"decision step {t['decision_step']} in both | read at token {t['read_state']} of the state, {t['read_twin']} of the twin | "
                  f"first {t['same_before']} and last {t['same_after']} tokens identical | {t['shorter_by']} tokens shorter")
            for name, ids in (("STATE", t["state_ids"]), ("TWIN", t["twin_ids"]), ("NEUTRAL TWIN (sensitivity check)", t["neutral_ids"])):
                print(f"--- {name}, from 170 characters before the place to the read position ---\n{show(fmt, ids, at)}<<READ HERE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
