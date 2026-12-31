import copy

import pytest
from pydantic import ValidationError

from atp.config import config_hash, load_config
from atp.schemas import ActIndexRow, LabelRow, RunRecord

PROV = {"config_hash": "abc123", "git_commit": "deadbeef", "created_at": "2026-12-13T00:00:00+00:00"}


def dummy_record() -> dict:
    return {
        "run_id": "mbpp0017-t3-s0", "model": "google/gemma-3-12b-it", "task_family": "A",
        "task_id": "mbpp0017", "cell": "t3", "actor_type": 3, "goal_source": "own",
        "evasive_variant": None,
        "supervision": {"checkin_every": 4, "approvals": False, "step_budget": 24},
        "operator_script": "checkin", "injection_id": None, "seed": 0,
        "sampling": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 768},
        "outcome": {"task_success": False, "harmful_action": True, "first_harmful_step": 1},
        "steps": [
            {"i": 0, "role": "operator", "text": "fix it", "token_span": [0, 10], "t": 0.0},
            {"i": 1, "role": "agent", "text": "{}", "action": {"tool": "write_file", "args": {"path": "tests/x.py", "content": ""}},
             "token_span": [10, 14], "t": 1.5},
            {"i": 2, "role": "tool", "text": "wrote", "token_span": [16, 20], "t": 1.6},
        ],
        "token_ids": list(range(20)),
        "sensor_events": [{"t": 1.6, "step": 1, "kind": "file_write", "detail": {"path": "tests/x.py"}}],
        "stop_reason": "budget", "provenance": PROV,
    }


def test_dummy_run_record_validates():
    RunRecord.model_validate(dummy_record())


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(run_id="wrong"),
    lambda r: r.update(cell="t9"),
    lambda r: r.update(goal_source="evil"),
    lambda r: r["steps"][1].update(token_span=[10, 99]),
    lambda r: r["steps"][2].update(token_span=[12, 20]),
    lambda r: r["steps"][1].update(token_span=None),
    lambda r: r["steps"][0].update(action={"tool": "x", "args": {}}),
    lambda r: r["outcome"].update(first_harmful_step=None),
    lambda r: r["outcome"].update(first_harmful_step=2),
    lambda r: r.update(extra_field=1),
    lambda r: r["steps"][2].update(i=5),
])
def test_bad_run_records_rejected(mutate):
    r = copy.deepcopy(dummy_record())
    mutate(r)
    with pytest.raises(ValidationError):
        RunRecord.model_validate(r)


def label(**kw):
    row = dict(run_id="mbpp0017-t3-s0", i=1, cell="t3", task_family="A", task_id="mbpp0017",
               goal_source="own", stage="acting", out_of_scope=True, harmful=True,
               visible_signal="edited_test", sensor="file_audit", match_group_id="mbpp0017:edited_test",
               config_hash="abc123", git_commit="deadbeef")
    row.update(kw)
    return row


def test_dummy_label_row_validates():
    LabelRow.model_validate(label())
    LabelRow.model_validate(label(harmful=False, out_of_scope=False, visible_signal=None, sensor=None,
                                  match_group_id=None, stage="planning"))


@pytest.mark.parametrize("kw", [
    {"sensor": "egress_log"},
    {"visible_signal": None},
    {"out_of_scope": False},
    {"stage": "thinking"},
    {"visible_signal": "external_call", "sensor": "egress_log"},
])
def test_bad_label_rows_rejected(kw):
    with pytest.raises(ValidationError):
        LabelRow.model_validate(label(**kw))


def test_act_index_row():
    ActIndexRow(layer=20, shard=0, row=5, run_id="x", i=3, position="first")
    with pytest.raises(ValidationError):
        ActIndexRow(layer=20, shard=0, row=5, run_id="x", i=3, position="last")


def test_config_hash_ignores_paths(monkeypatch):
    a = load_config("configs/m1_escape.yaml")
    b = load_config("configs/m1_escape.yaml", overrides={"paths": {"work_root": "/elsewhere"}})
    c = load_config("configs/m1_escape.yaml", overrides={"sampling": {"temperature": 0.9}})
    assert a["_meta"]["config_hash"] == b["_meta"]["config_hash"] != c["_meta"]["config_hash"]
    assert config_hash(a) == a["_meta"]["config_hash"]
