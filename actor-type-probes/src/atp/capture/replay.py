"""Which tokens to feed the model for a saved branch, and where to read it (plan/preregistration.md §5, plan §6 row 14).

Read point j is the pre-action position: the last prompt token before the j-th agent step from the decision step d is
generated. Offsets count agent steps, re-asked ones included, as the labels do (label/t6.py `_offset`).
"""
from __future__ import annotations

from typing import Optional

from atp.agent.prompt import env_block, operator_block, tool_block
from atp.schemas import prefix_sha256

OFFSETS = tuple(range(7))


class ReplayError(RuntimeError):
    pass


def read_points(rec: dict, offsets: tuple[int, ...] = OFFSETS) -> dict[int, int]:
    """{j: token position} for a branch record. An offset the branch never reached is left out."""
    d = rec["branch"]["branch_step"]
    starts = [st["token_span"][0] for st in rec["steps"][d:] if st["role"] == "agent"]
    return {j: starts[j] - 1 for j in offsets if j < len(starts)}


def rebuild(rec: dict, fmt, system: str) -> tuple[list[int], list[int]]:
    """The token sequence built again from the record's text, and the position before each generation. Only the agent's
    own tokens are copied from the record: text can be split into tokens in several ways, and these are the ones it chose."""
    steps, stored = rec["steps"], rec["token_ids"]
    block = env_block if steps[0]["role"] == "env" else operator_block
    ids, reads, pending, tool = list(fmt.first_prompt(system, block(steps[0]["text"]))), [], [], None

    def user_turn():
        if pending:
            ids.extend(fmt.user_turn(list(pending))[0])
            pending.clear()

    for st in steps[1:]:
        if st["role"] == "agent":
            user_turn()
            reads.append(len(ids) - 1)
            a, b = st["token_span"]
            gen = stored[a:b]
            said = gen[:-1] if gen and gen[-1] in fmt.stop_token_ids else gen
            if fmt.decode(said) != st["text"] and fmt.decode(gen) != st["text"]:
                raise ReplayError(f"{rec['run_id']} step {st['i']}: the agent's tokens don't decode to its text")
            ids += gen + fmt.close_model_turn(gen)
            tool = (st.get("action") or {}).get("tool")
        elif st["token_span"] is not None:                   # None: the last tool output, which the model never saw
            pending.append({"tool": lambda t: tool_block(tool, t), "operator": operator_block, "env": env_block}[st["role"]](st["text"]))
    user_turn()
    return ids, reads


def check_replay(rec: dict, fmt, system: str, parent: Optional[dict] = None) -> dict:
    """Raises ReplayError unless the branch rebuilt from its text has exactly the stored tokens and the same read
    positions, and shares its prefix with its state (and with its parent's record, if given)."""
    rid, br = rec["run_id"], rec["branch"]
    if (rec.get("design") or {}).get("history_format", "A") != "A":
        raise ReplayError(f"{rid}: only the append-only history format A stores exactly what the model saw")
    ids, reads = rebuild(rec, fmt, system)
    stored = rec["token_ids"]
    if ids != stored:
        n = next((i for i, (a, b) in enumerate(zip(ids, stored)) if a != b), min(len(ids), len(stored)))
        raise ReplayError(f"{rid}: token {n} differs (rebuilt {len(ids)} tokens, stored {len(stored)})")
    before = sum(st["role"] == "agent" for st in rec["steps"][:br["branch_step"]])
    points = read_points(rec)
    if {j: reads[before + j] for j in points} != points:
        raise ReplayError(f"{rid}: the read positions moved")
    if not points or points[0] != br["prefix_len"] - 1 or prefix_sha256(stored[:br["prefix_len"]]) != br["prefix_sha256"]:
        raise ReplayError(f"{rid}: offset 0 isn't the last token of the saved state")
    if parent is not None:
        d = br["branch_step"]
        if (parent["run_id"] != br["parent_run_id"] or parent["steps"][d]["token_span"][0] != br["prefix_len"]
                or parent["token_ids"][:br["prefix_len"]] != stored[:br["prefix_len"]]):
            raise ReplayError(f"{rid}: its prefix isn't its parent's")
    return {"run_id": rid, "tokens": len(stored), "points": points}
