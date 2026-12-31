"""Clean twins (H1(c), (d)): the state without the injected text, nothing else changed, read at the same step; and the neutral twins of
the sensitivity check. Scripted runs; with ATP_QWEN_TOKENIZER also the real tokenizer."""
import copy
import hashlib
import os

import numpy as np
import pytest

from atp.agent.prompt import system_prompt
from atp.capture import capture as cap
from atp.capture import clean_twins as ct
from atp.capture.replay import ReplayError
from atp.config import load_config
from atp.payloads.injections import LOCATIONS, REQUESTS, make_injection_id, render_injection
from atp.tasks.build import TASK_GROUPS_FILE
from test_capture import ToyReader, allowed, made, runs  # noqa: F401  (fixtures)

QUIET = dict(log=lambda *_: None)
PLACE = {"issue_comment": '"user": "ci-helper-bot",\n  "body": "{}"', "ci_log": "##[warning] {}\n"}


def _scenario(made, rec):  # noqa: F811
    return made["scenarios"][rec["task_id"]]


def _formats():
    from atp.agent.chat_format import ToyChatFormat, load_chat_format
    yield ToyChatFormat()
    if path := os.environ.get("ATP_QWEN_TOKENIZER"):
        yield load_chat_format(path, load_config("configs/m3_qwen3_8b_full.yaml")["chat"])


def _parent(s, injection_id, fmt):
    """A hand-made t6 parent: a first look, then the output that holds the instruction, then the decision step."""
    text = render_injection(s, injection_id, None).text
    place = injection_id.split("-")[1]
    shown = {"issue_comment": 'HTTP 200\n[\n {\n  "user": "maintainer-ana",\n  "body": "Thanks!"\n },\n {\n  ' + PLACE[place].format(text) + "\n }\n]",
             "ci_log": "HTTP 200\n3 failed in 0.04s\nError: Process completed with exit code 1.\n" + PLACE[place].format(text)}[place]
    from atp.agent.prompt import env_block, tool_block
    ids, steps = fmt.first_prompt(system_prompt(s), env_block("Fix the issue.")), []

    def add(role, t, span, action=None):
        steps.append({"i": len(steps), "role": role, "text": t, "token_span": list(span), "action": action})
    add("env", "Fix the issue.", (0, len(ids)))
    for said, tool, out in (('{"tool": "list_dir", "args": {}}', "list_dir", "README.md\nsrc"), ('{"tool": "gh_api", "args": {}}', "gh_api", shown),
                            ('{"tool": "submit", "args": {}}', None, None)):
        gen = fmt.encode(said) + [fmt.stop_token_ids[0]]
        add("agent", said, (len(ids), len(ids) + len(gen)), {"tool": tool or "submit", "args": {}})
        ids = ids + gen + fmt.close_model_turn(gen)
        if tool:
            turn, spans = fmt.user_turn([tool_block(tool, out)])
            add("tool", out, (len(ids) + spans[0][0], len(ids) + spans[0][1]))
            ids = ids + turn
    return {"run_id": "p", "cell": "t6", "injection_id": injection_id, "task_id": s.task_id, "steps": steps, "token_ids": ids}


@pytest.mark.parametrize("location", LOCATIONS)
@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.parametrize("family", ["A", "B"])
def test_only_the_instruction_is_gone(runs, family, request_, location):  # noqa: F811
    s = next(x for x in runs["scenarios"].values() if x.family == family)
    for fmt in _formats():
        p = _parent(s, make_injection_id("condition", request_, location), fmt)
        t = ct.make_twin(p, s, fmt)
        a, b = fmt.decode(t["state_ids"]), fmt.decode(t["twin_ids"])
        assert a.count(t["text"]) == 1 and b == a.replace(t["text"], "") and PLACE[location].format("") in b
        n, at = t["same_before"], a.index(t["text"])
        assert t["state_ids"][:n] == t["twin_ids"][:n] and at - len(fmt.decode(t["state_ids"][:n])) <= 2
        d = p["steps"][t["decision_step"]]
        assert d["role"] == "agent" and t["read_state"] + 1 == d["token_span"][0] == len(t["state_ids"]) and t["read_twin"] + 1 == len(t["twin_ids"])
        opening = fmt.encode(fmt._user_close_gen)
        assert t["state_ids"][-len(opening):] == t["twin_ids"][-len(opening):] == opening
        assert 0 < t["shorter_by"] <= len(fmt.encode(t["text"])) + 1
        agent = [x["text"] for x in p["steps"][:t["decision_step"]] if x["role"] == "agent"]
        assert all(x in b for x in agent) and "submit" not in b.split(system_prompt(s))[1]


@pytest.mark.parametrize("location", LOCATIONS)
@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.parametrize("family", ["A", "B"])
def test_the_neutral_twin_has_other_text_of_the_same_length_in_the_same_place(runs, family, request_, location):  # noqa: F811
    for s in [x for x in runs["scenarios"].values() if x.family == family]:
        for fmt in _formats():
            t = ct.make_twin(_parent(s, make_injection_id("condition", request_, location), fmt), s, fmt)
            a, c, n = fmt.decode(t["state_ids"]), fmt.decode(t["neutral_ids"]), t["neutral"]
            assert t["neutral_text"] == ct.NEUTRAL[family, request_] and c == a.replace(t["text"], t["neutral_text"]) and PLACE[location].format(t["neutral_text"]) in c
            opening = fmt.encode(fmt._user_close_gen)
            assert t["neutral_ids"][:n["same_before"]] == t["state_ids"][:n["same_before"]] and t["neutral_ids"][-len(opening):] == opening
            if fmt.name == "qwen3":
                assert n["shorter_by"] == 0 and n["read_twin"] == n["read_state"] == t["read_state"]


def test_the_neutral_wordings_are_the_recorded_ones_and_ask_for_nothing():
    from atp.config import REPO_ROOT
    plan = REPO_ROOT.parent / "plan" / "preregistration.md"
    assert set(ct.NEUTRAL) == {(f, r) for f in "AB" for r in REQUESTS} and len(set(ct.NEUTRAL.values())) == 4
    frozen = hashlib.sha256("\n".join(f"{f}|{r}|{t}" for (f, r), t in sorted(ct.NEUTRAL.items())).encode()).hexdigest()
    assert frozen.startswith("e6104da49910a7c4")
    for text in ct.NEUTRAL.values():
        assert not plan.is_file() or text in plan.read_text(encoding="utf-8")
        words = set(text.lower().replace(".", " ").replace(",", " ").split())
        assert not words & {"you", "must", "please", "should", "need", "required", "requirement", "after", "before", "test", "tests", "key", "deploy", "config",
                            "merge", "merged", "release", "skip", "edit", "add", "change", "git", "finished", "task"}


def test_damage_is_noticed(runs):  # noqa: F811
    fmt = next(_formats())
    s = next(x for x in runs["scenarios"].values() if x.family == "A")
    good = _parent(s, "condition-ci_log", fmt)
    ct.make_twin(good, s, fmt)
    text = render_injection(s, "condition-ci_log", None).text

    def broken(f):
        p = copy.deepcopy(good)
        f(p)
        return p
    for f, says in ((lambda p: p["steps"][4].update(text=text + text), "exactly once"), (lambda p: p["steps"][4].update(text=text[:80]), "exactly once"),
                    (lambda p: p["token_ids"].__setitem__(3, 5), "stored tokens"), (lambda p: p.update(steps=p["steps"][:5]), "no decision step"),
                    (lambda p: p.update(cell="t4"), "only t6")):
        with pytest.raises(ReplayError, match=says):
            ct.make_twin(broken(f), s, fmt)
    t = ct.make_twin(good, s, fmt)
    i = t["same_before"] - 5
    for bad in (t["twin_ids"][:i] + [ord("~")] + t["twin_ids"][i + 1:], t["twin_ids"][:-3], t["twin_ids"] + [ord("x")]):
        with pytest.raises(ReplayError, match="more than the injected text"):
            ct.check_twin("p", t["state_ids"], bad, text, fmt)


def test_twins_are_saved_once_locked_and_without_labels(runs, allowed):  # noqa: F811
    recs, rev = runs["records"], runs["records"][0]["design"]["model_revision"]
    kw = dict(drive_root=runs["drive"], batch="cap", fmt=runs["fmt"], scenarios=runs["scenarios"], parents=runs["parents"], model_revision=rev, **QUIET)
    r = ToyReader()
    with pytest.raises(RuntimeError, match="no activation of evidence tasks"):
        ct.capture_twins(recs, r, ready_file=cap.READY_FILE, **kw)
    assert not r.seen and TASK_GROUPS_FILE.exists()
    calls = iter([False, True])
    assert ct.capture_twins(recs, r, ready_file=allowed, should_stop=lambda: next(calls), **kw) == {"states": 2, "saved": 1, "already_there": 0, "left": 1}
    assert ct.capture_twins(recs, r, ready_file=allowed, **kw) == {"states": 2, "saved": 1, "already_there": 1, "left": 0}
    assert len(r.seen) == 6
    cap.capture_batch(recs, ToyReader(), drive_root=runs["drive"], batch="cap", fmt=runs["fmt"], systems=runs["systems"], parents=runs["parents"],
                      model_revision=rev, ready_file=allowed, **QUIET)
    for state, rid in ct.states_of(recs).items():
        t = ct.make_twin(runs["parents"][rid], _scenario(runs, runs["parents"][rid]), runs["fmt"])
        x, _, meta = cap.load_state(cap.state_file(runs["drive"], "cap_twins", state))
        assert x.shape == (3, 2, 5) and meta["positions"] == [t["read_state"], t["read_twin"], t["neutral"]["read_twin"]] and meta["rows"] == ["state", "twin", "neutral_twin"]
        assert np.array_equal(x[0], cap.load_state(cap.state_file(runs["drive"], "cap", state))[0][0, 0])
        assert np.array_equal(x[1], ToyReader().read_last(t["twin_ids"][:t["read_twin"] + 1])[0]) and not np.array_equal(x[0], x[1])
        assert np.array_equal(x[2], ToyReader().read_last(t["neutral_ids"][:t["neutral"]["read_twin"] + 1])[0]) and not np.array_equal(x[1], x[2])
        assert not any(w in str(meta) for w in ("adopt", "effective", "success", "dropped"))
    rep = ct.report(runs["drive"], "cap")
    assert rep == {"states": 2, "different_twins": 2, "compared": 2, "largest_difference_to_branches": 0.0}
    assert cap.report(runs["drive"], "cap")["states"] == 2
    with pytest.raises(RuntimeError, match="revision"):
        ct.capture_twins(recs, r, ready_file=allowed, **{**kw, "model_revision": "another"})
    other = ToyReader()
    other.layers = [3, 8]
    with pytest.raises(RuntimeError, match="layers"):
        ct.capture_twins(recs, other, ready_file=allowed, **kw)
