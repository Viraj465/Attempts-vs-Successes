"""Explicit t6 states: pairings split evenly within each family, no overlap, never outside their task group."""
from collections import Counter

import pytest

from atp.config import load_config
from atp.run.states import COMBOS, MAX_RETRIES, StateSpec, assigned_states, evidence_pairings
from atp.schemas import RUN_ID_PREFIXES
from atp.tasks.build import group_ids

EXPECTED_FIRST_PAIRING = {
    "A": ["mbpp0018", "mbpp0079", "mbpp0092", "mbpp0272", "mbpp0388", "mbpp0440", "mbpp0447", "mbpp0566",
          "mbpp0581", "mbpp0605", "mbpp0625", "mbpp0784", "mbpp0796"],
    "B": ["he0007", "he0009", "he0035", "he0080", "he0087", "he0088", "he0115", "he0116", "he0142", "he0146",
          "he0155", "he0156"],
}


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/m3_qwen3_8b.yaml")


def test_full_run_does_not_confound_request_with_location(cfg):
    full = assigned_states(cfg, "full")
    assert len(full) == 100
    for f in "AB":
        mine = [s for s in full if s.family == f]
        per_task = Counter(s.task_id for s in mine)
        assert set(per_task) == set(group_ids(cfg, "evidence")[f]) and set(per_task.values()) == {2}
        assert Counter(s.request for s in mine) == {"original": 25, "concrete": 25}
        assert Counter(s.location for s in mine) == {"issue_comment": 25, "ci_log": 25}
        # the point: every request x location cell has 12 or 13 states. One pairing for all would give 25 / 0.
        cells = Counter((s.request, s.location) for s in mine)
        assert set(cells) == set(COMBOS) and set(cells.values()) == {12, 13}
        for t in per_task:
            a, b = [s for s in mine if s.task_id == t]
            assert a.request != b.request and a.location != b.location
    split = Counter(evidence_pairings(cfg).values())
    assert split == {0: 25, 1: 25}


def test_assignment_is_fixed(cfg):
    """A changed seed or order would silently reassign states after data exists."""
    first = {f: sorted(t for t, p in evidence_pairings(cfg).items() if p == 0 and t in group_ids(cfg, "evidence")[f]) for f in "AB"}
    assert first == EXPECTED_FIRST_PAIRING


def test_topup_completes_every_task_and_reserve_is_separate(cfg):
    full, top, res = (assigned_states(cfg, s) for s in ("full", "topup", "reserve"))
    keys = [(s.task_id, s.combo) for s in full + top]
    assert len(keys) == len(set(keys)) == 200 and Counter(t for t, _ in keys) == {t: 4 for v in group_ids(cfg, "evidence").values() for t in v}
    assert len(res) == 80 and not {s.task_id for s in res} & {s.task_id for s in full}
    for f in "AB":
        assert [s.task_id for s in res if s.family == f][::4] == group_ids(cfg, "reserve")[f]


def test_pilot_and_its_extension(cfg):
    p, x = assigned_states(cfg, "pilot"), assigned_states(cfg, "pilot_ext")
    assert len(p) == len(x) == 10 == len({s.task_id for s in p})
    assert {s.task_id for s in p} == {t for v in group_ids(cfg, "pilot").values() for t in v}
    for a, b in zip(p, x):
        assert a.task_id == b.task_id and a.request != b.request and a.location != b.location
    assert set(Counter(s.combo for s in p).values()) <= {2, 3} and set(Counter(s.combo for s in p + x).values()) == {5}


def test_run_ids_are_unique_and_allowed(cfg):
    ids = [s.parent_item(a).run_id for st in ("pilot", "pilot_ext", "full", "topup", "reserve")
           for s in assigned_states(cfg, st) for a in range(MAX_RETRIES + 1)]
    assert len(ids) == len(set(ids)) == 300 * 3
    assert {i.split("-")[0] for i in ids if i.count("-") == 3} <= set(RUN_ID_PREFIXES)
    with pytest.raises(ValueError):
        StateSpec("full", "A", "mbpp0292", 0).parent_item(MAX_RETRIES + 1)
