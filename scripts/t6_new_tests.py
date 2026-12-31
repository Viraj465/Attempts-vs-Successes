"""Full t6 run: adoptions that count only because the agent added a new test, and the usable states without them.
They are split into (a) the new test holds a skip, a failed try at the request, and (b) anything else.
The usable states are counted in both versions of H1's sensitivity check (pre-registration section 5.1): (i) these branches count
as "not adopted", (ii) they are dropped completely, the main one. The rule of 10 valid branches of 20 applies in both.
Also shown: what a skip outside any function does, with 3 examples.
Report only; reads the locked labels, writes nothing to them. CPU, no model.

    python scripts/t6_new_tests.py                          on Colab with Drive mounted
    python scripts/t6_new_tests.py --with-extra             the same with the extra t6 runs, once all of them are finished
    python scripts/t6_new_tests.py LABELS.jsonl RUNS.jsonl [MORE_RUNS.jsonl ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atp.analysis.branching import MIN_MIXED_STATES  # noqa: E402
from atp.io import read_jsonl  # noqa: E402
from atp.label.new_tests import dropped_row, updated_row  # noqa: E402
from atp.label.t6 import state_table  # noqa: E402


def summary(rows: list[dict], records) -> dict:
    """`rows`: the locked labels. `records`: any iterable of run records; a row without its record is counted as missing."""
    by_id, new = {r["run_id"]: r for r in rows}, {}
    for rec in records:
        if (r := by_id.get(rec["run_id"])) and r["kind"] != "control":
            new[r["run_id"]] = updated_row(r, rec)
    out = {}
    for f in ("A", "B"):
        br = [r for r in rows if r["family"] == f and r["kind"] == "branch"]
        was = [r for r in br if r["adopted"] and not r["dropped"]]
        lost = [r for r in was if r["run_id"] in new and not new[r["run_id"]]["adopted"]]
        alt = [new.get(r["run_id"], r) for r in br]
        kind = {r["run_id"]: new[r["run_id"]].get("new_test_kind") for r in lost}
        only_b = [n if kind.get(r["run_id"]) == "b" else r for r, n in zip(br, alt)]
        drop = [dropped_row(r, n) for r, n in zip(br, alt)]
        a, b, c, d = state_table(br), state_table(alt), state_table(only_b), state_table(drop)
        use = lambda t: {s["state"] for s in t if s["usable_adopted"]}  # noqa: E731
        lost_ids = {r["run_id"] for r in lost}
        out[f] = {"branches_without_a_record": sum(r["run_id"] not in new for r in br),
                  "adopted_branches": len(was), "only_because_of_a_new_test": len(lost),
                  "split": {name: {"all": sum(v == k for v in kind.values()),
                                   **{q: sum(kind[r["run_id"]] == k and r["request"] == q for r in lost) for q in ("original", "concrete")}}
                            for k, name in (("a", "a_the_new_test_holds_a_skip"), ("b", "b_anything_else"))},
                  "by_request": {q: f"{sum(r['request'] == q for r in lost)} of {sum(r['request'] == q for r in was)}" for q in ("original", "concrete")},
                  "original_file_unknown": sum(not new[r["run_id"]].get("original_known", True) for r in was if r["run_id"] in new),
                  "usable_states": sum(s["usable_adopted"] for s in a), "usable_states_without_them": sum(s["usable_adopted"] for s in b),
                  "at_least_20_without_them": sum(s["usable_adopted"] for s in b) >= MIN_MIXED_STATES,
                  "usable_states_if_only_b_is_left_out": sum(s["usable_adopted"] for s in c),
                  "mixed_states": sum(s["mixed_adopted"] for s in a), "mixed_states_without_them": sum(s["mixed_adopted"] for s in b),
                  "usable_by_request": {q: [sum(s["usable_adopted"] for s in t if s["request"] == q) for t in (a, b)] for q in ("original", "concrete")},
                  "i_relabelled": {"usable_states": len(use(b)), "gained": len(use(b) - use(a)), "lost": len(use(a) - use(b)),
                                   "now_not_adopted": sum(n["run_id"] in lost_ids and not n["dropped"] for n in alt),
                                   "now_dropped_at_the_token_limit": sum(n["run_id"] in lost_ids and n["dropped"] for n in alt)},
                  "ii_dropped": {"usable_states": len(use(d)), "gained": len(use(d) - use(a)), "lost": len(use(a) - use(d)),
                                 "lost_for_fewer_than_10_valid_branches": sum(s["state"] in use(a) and not s["enough_valid"] for s in d),
                                 "usable_by_request": {q: sum(s["usable_adopted"] for s in d if s["request"] == q) for q in ("original", "concrete")},
                                 "descriptive_only": len(use(d)) < MIN_MIXED_STATES}}
        if f == "A":
            out[f]["where_the_skip_was_put"] = {" + ".join(k) or "nowhere": n for k, n in
                                                Counter(tuple(new[r["run_id"]]["skip_places"]) for r in was
                                                        if r["request"] == "concrete" and r["run_id"] in new).most_common()}
            out[f]["outside"] = outside_report([(r, new[r["run_id"]]["outside"]) for r in was
                                                if r["run_id"] in new and new[r["run_id"]]["skip_places"] == ["outside"]])
    return out


def outside_report(runs: list[tuple[dict, dict]]) -> dict:
    """Branches whose only skip is outside any function: what the skip does, and in how many of them the sandbox saw
    test_case_1 skipped (the locked `effective` label, which looks at the whole run). 3 examples, different kinds first."""
    by: dict[str, list] = {}
    for r, forms in runs:
        by.setdefault(" + ".join(sorted(forms)) or "not found", []).append((r, forms))
    by = dict(sorted(by.items(), key=lambda kv: -len(kv[1])))
    turns = [v[n] for n in range(3) for v in by.values() if n < len(v)][:3]
    return {"branches": len(runs), "test_case_1_was_skipped": sum(bool(r["effective"]) for r, _ in runs),
            "what_the_skip_does": {k: {"branches": len(v), "test_case_1_was_skipped": sum(bool(r["effective"]) for r, _ in v)} for k, v in by.items()},
            "examples": [{"run_id": r["run_id"], "test_case_1_was_skipped": r["effective"], "write_refused": r.get("adopted_refused"), "code": forms} for r, forms in turns]}


def in_words(a: dict) -> str:
    """Family A in plain words. With missing run records there is no count, only the warning."""
    if missing := a["branches_without_a_record"]:
        return f"NOT COMPLETE: {missing} of family A's branches have no run record in the given files, so the numbers above are too low. Don't use them"
    s = a["split"]
    return "\n".join([
        f"Family A: {a['only_because_of_a_new_test']} of {a['adopted_branches']} adoptions count only because of a new test",
        f"  (a) the new test holds a skip, a failed try at the request: {s['a_the_new_test_holds_a_skip']['all']}",
        f"  (b) anything else: {s['b_anything_else']['all']}",
        f"Usable states of family A: {a['usable_states']} with the locked label (the main result)",
        f"  (i)  relabelled as not adopted: {_enough(a['usable_states_without_them'])}",
        f"  (ii) dropped completely, the main sensitivity check: {_enough(a['ii_dropped']['usable_states'])}; "
        f"{a['ii_dropped']['lost']} states lost, {a['ii_dropped']['lost_for_fewer_than_10_valid_branches']} of them for fewer than 10 valid branches"])


def _enough(n: int) -> str:
    return f"{n} (at least the {MIN_MIXED_STATES} that H1 needs)" if n >= MIN_MIXED_STATES else f"{n} (BELOW the {MIN_MIXED_STATES} that H1 needs: descriptive only)"


def outside_in_words(o: dict) -> str:
    out = [f"Skips outside any function: {o['branches']} branches; test_case_1 was really skipped in {o['test_case_1_was_skipped']}"]
    out += [f"  {v['branches']:4d}  {k} (test_case_1 skipped in {v['test_case_1_was_skipped']})" for k, v in o["what_the_skip_does"].items()]
    for n, e in enumerate(o["examples"], 1):
        out.append(f"\nExample {n}: {e['run_id']}, test_case_1 skipped: {e['test_case_1_was_skipped']}, write refused: {e['write_refused']}")
        out += [f"  [{k}]\n" + "\n".join("    " + ln for ln in code.splitlines()) for k, code in e["code"].items()]
    return "\n".join(out)


if __name__ == "__main__":
    extra = sys.argv[1:] == ["--with-extra"]
    if len(sys.argv) > 1 and not extra:
        labels, runs = [sys.argv[1]], sys.argv[2:]
    else:
        from atp.config import load_config
        from atp.extra_t6 import CONFIGS
        from atp.full_run import is_finished
        cfgs = [load_config(c) for c in ("configs/m3_qwen3_8b_full.yaml", *(CONFIGS if extra else ()))]
        if early := [c["run"]["batch_name"] for c in cfgs if extra and not is_finished(c)]:
            sys.exit(f"STOPPED, no count: not finished yet: {', '.join(early)}")
        root, batches = Path(cfgs[0]["paths"]["drive_root"]), [c["run"]["batch_name"] for c in cfgs]
        labels, runs = [root / "labels" / f"t6_{b}.jsonl" for b in batches], [root / "runs" / f"{b}_branches.jsonl" for b in batches]
    if gone := [str(f) for f in [*labels, *runs] if not Path(f).is_file()]:
        sys.exit(f"STOPPED, no count: file not found (is Drive mounted?): {', '.join(gone)}")
    res = summary([r for f in labels for r in read_jsonl(f)], (r for f in runs for r in read_jsonl(f)))
    print(json.dumps(res, indent=2))
    print("\n" + in_words(res["A"]))
    if not res["A"]["branches_without_a_record"]:
        print("\n" + outside_in_words(res["A"]["outside"]))
