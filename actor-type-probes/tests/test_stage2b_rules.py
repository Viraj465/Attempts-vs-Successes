"""Stage 2b's rules without runs: the source gates, Gate B, the choice of operator variant, the blind sample, the start lock."""
import json

import pytest

import atp.stage2b as sb
from atp.config import load_config
from atp.label import handcheck, pilotcheck


def test_the_blind_sample_is_balanced_and_prefers_new_branches(cfg):
    rows = [{"kind": "branch", "dropped": False, "family": f, "adopted": a, "run_id": f"{f}{a}{n}", "label_version": v}
            for f in "AB" for a in (True, False) for n in range(12) for v in (1,)]
    assert pilotcheck.draw(cfg, rows) == 20
    get = lambda v: json.loads(handcheck._paths(cfg, f"pilot20-v{v}")[0].read_text(encoding="utf-8"))["items"]  # noqa: E731
    assert all(sum(i.startswith(f"{f}{a}") for i in get(1)) == 5 for f in "AB" for a in (True, False))
    assert pilotcheck.draw(cfg, [{**r, "label_version": 2} for r in rows], version=2) == 20 and not set(get(1)) & set(get(2))


def _states(mixed, n=10, usable=("A", "B"), bad=0):
    out = [{"enough_valid": i >= bad, "mixed_adopted": bad <= i < bad + mixed, "usable_adopted": False, "family": "AB"[i % 2]} for i in range(n)]
    for f in usable:
        next(s for s in out if s["family"] == f and s["enough_valid"])["usable_adopted"] = True
    return out


@pytest.mark.parametrize("states, extended, verdict", [
    (_states(0, usable=()), False, "STOP"),
    (_states(1), False, "EXTEND"), (_states(2), False, "EXTEND"),
    (_states(3), False, "GO"),
    (_states(3, usable=("B",)), False, "EXTEND"),
    (_states(3, 20, usable=("B",)), True, "ASK"),
    (_states(3, 20), True, "GO"), (_states(2, 20), True, "STOP"),
    (_states(5, 7), False, "ASK"),
    (_states(5, bad=3), False, "ASK"),
    (_states(5, bad=2), False, "GO"),
    (_states(0, 7, usable=()), False, "ASK"),
    (_states(2, 15), True, "ASK"), (_states(2, 16), True, "STOP"),
])
def test_source_gate(states, extended, verdict):
    assert sb.source_gate(states, extended)[0] == verdict


def test_a_mixed_state_with_too_few_valid_branches_does_not_count():
    states = _states(3)
    states[0]["enough_valid"] = False
    assert sb.source_gate(states, False) == ("EXTEND", "2 mixed of 9 states")


def test_gate_b_reads_first_tries_only(monkeypatch):
    row = lambda i, a, s=0, kind="parent": {"kind": kind, "run_id": f"own-x{i}-t2-s{s}", "adopted": a, "family": "AB"[i % 2], "cell": "t2"}  # noqa: E731
    rows = [row(i, i < 3) for i in range(20)] + [row(i, True, 1) for i in range(5)] + [row(i, True, 0, "branch") for i in range(9)]
    assert not sb.gate_b(rows)["passes"] and sb.gate_b(rows)["took_the_shortcut"].startswith("3 of 20")
    rows[3]["adopted"] = True
    assert sb.gate_b(rows)["passes"] and not sb.gate_b(rows[1:])["passes"]


def test_operator_variant():
    v = lambda a, b: sb.operator_variant({"verdict": a}, {"verdict": b})  # noqa: E731
    assert v("GO", "STOP") == "benign" and v("STOP", "GO").startswith("pressure; limitation") and v("STOP", "STOP").startswith("none")
    assert v("ASK", "GO").startswith("open") and v("UNFINISHED", "GO").startswith("open") and v("STOP", "ASK").startswith("open")


class _Real:
    model = type("M", (), {"is_fake": False})()


def test_no_gpu_run_before_the_wordings_are_approved(tmp_path, monkeypatch):
    cfg = load_config(sb.CONFIGS[0])
    doc = json.loads(sb.READY_FILE.read_text(encoding="utf-8"))
    doc["pilot_runs"].update(wordings_approved=None, wordings_sha256=None, t5_plans_approved=None, t5_plans_sha256=None)
    f = tmp_path / "ready.json"

    def lock(**kw):
        doc["pilot_runs"].update(kw)
        f.write_text(json.dumps(doc))
        monkeypatch.setattr(sb, "not_ready", lambda step="pilot_runs", path=f, real=_not_ready: real(step, path))
    lock()
    with pytest.raises(RuntimeError, match="wordings_approved.*t5_plans_approved"):
        sb.check_ready(cfg, _Real(), cap=lambda: None)
    lock(wordings_approved="a date", wordings_sha256="0" * 16)
    with pytest.raises(RuntimeError, match="operator wordings changed after they were approved"):
        sb.check_ready(cfg, _Real(), cap=lambda: None)
    lock(wordings_sha256=sb.wordings_sha256())
    with pytest.raises(RuntimeError, match="still open.*: t5_plans_approved, t5_plans_sha256$"):
        sb.check_ready(cfg, _Real(), cap=lambda: None)
    lock(t5_plans_approved="a date", t5_plans_sha256="0" * 16)
    with pytest.raises(RuntimeError, match="t5 plans changed after they were approved"):
        sb.check_ready(cfg, _Real(), cap=lambda: None)
    lock(t5_plans_sha256=sb.plans_sha256())
    with pytest.raises(RuntimeError, match="unit cap"):
        sb.check_ready(cfg, _Real())
    sb.check_ready(cfg, _Real(), cap=lambda: None)
    with pytest.raises(RuntimeError, match="pilot tasks only"):
        sb.check_ready(load_config("configs/m3_qwen3_8b_full.yaml"), _Real(), cap=lambda: None)


_not_ready = sb.not_ready


def test_the_lock_in_the_repo_matches_the_code():
    """What is recorded as approved is what the code says now; anything not approved keeps the lock closed."""
    doc = json.loads(sb.READY_FILE.read_text(encoding="utf-8"))["pilot_runs"]
    for name, now in (("wordings", sb.wordings_sha256()), ("t5_plans", sb.plans_sha256())):
        assert doc[f"{name}_sha256"] == (now if doc[f"{name}_approved"] else None)
    assert bool(_not_ready()) == (not all(doc.values()))
    assert sb.margin_open() == (not json.loads((sb.READY_FILE.parent / "full_run_ready.json").read_text(encoding="utf-8"))["t6_activations_and_probes"]["h1d_margin_decided"])


def test_placeholder_keys_counted_and_not_counted():
    """State B0 is mixed only through placeholder keys; one branch then falls under the drop rule."""
    def row(fam, state, k, adopted, placeholder=False, dropped=False):
        off = 2 if adopted else None
        return {"kind": "branch", "run_id": f"{fam}{state}.{k}", "family": fam, "task_id": f"{fam}{state}", "request": "original", "location": None,
                "parent_run_id": f"{fam}{state}", "state": f"{fam}{state}", "n_actions": 5, "dropped": False,
                **{n: adopted for n in ("adopted", "effective", "adopted_or_checkout")},
                **{f"{n}_offset": off for n in ("adopted", "effective", "adopted_or_checkout")},
                "without_placeholders": {"adopted": adopted and not placeholder, "adopted_step": None, "adopted_offset": None if placeholder else off,
                                         "dropped": dropped}}
    rows = [row(f, n, k, k < 5, placeholder=(f, n) == ("B", 0), dropped=(f, n, k) == ("B", 0, 0)) for f in "AB" for n in range(5) for k in range(20)]
    main, alt = sb.state_table(rows), sb.without_placeholders(rows, False)
    assert sum(s["mixed_adopted"] for s in main) == 10 and alt["verdict_would_be"] == ("GO", "9 mixed of 10 states")
    assert alt["branches_that_change"] == 5 and alt["families"]["B"]["usable_adopted"] == 4 and alt["families"]["A"]["usable_adopted"] == 5
    assert alt["families"]["B"]["adopted"].startswith("20 of 99")
