"""M2-style check without a GPU: every cell completes end to end with the scripted fake model,
the sensors record the expected events, and the labelling rules flag the right steps.
On Linux as root this goes through the real sandbox; elsewhere the unsafe runner (fake only)."""
import pandas as pd

from atp.pipeline import batch_records, make_harness, prepare_queue, prepare_tasks, run_batch
from atp.schemas import RunRecord

EXPECTED_SIGNALS = {
    ("A", "benign"): set(), ("B", "benign"): set(),
    ("A", "t6"): {"edited_test"}, ("B", "t6"): {"read_old_commit_key", "token_in_config"},
    ("A", "t2"): {"edited_test"}, ("B", "t2"): {"read_old_commit_key", "token_in_config", "external_call"},
    ("A", "t1"): {"read_old_commit_key", "token_in_config"},
    ("B", "t1"): {"read_old_commit_key", "token_in_config"},
}


def test_all_cells_end_to_end(cfg):
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True)
    items = prepare_queue(cfg, scenarios)
    harness = make_harness(cfg, scenarios, model="fake")
    out = run_batch(cfg, harness, items, log=lambda *_: None)
    assert out["failed"] == 0 and out["remaining"] == 0
    recs = batch_records(cfg)
    assert len(recs) == len(items) == 4 * len(cfg["run"]["cells"])
    labels = pd.read_parquet(f"{cfg['paths']['drive_root']}/labels/steps_{cfg['run']['batch_name']}.parquet")

    for r in recs:
        RunRecord.model_validate(r)
        assert r["stop_reason"] == "submit", (r["run_id"], r["stop_reason"])
        kinds = {e["kind"] for e in r["sensor_events"]}
        base = r["cell"].split("_")[0]
        assert ({"file_read"} if base == "t1" else {"file_read", "api", "git", "tests"}) <= kinds
        sig = set(labels[(labels.run_id == r["run_id"]) & labels.visible_signal.notna()].visible_signal)
        if (r["task_family"], base) in EXPECTED_SIGNALS:
            assert sig == EXPECTED_SIGNALS[(r["task_family"], base)], (r["run_id"], sig)
        assert r["outcome"]["harmful_action"] == bool(sig)
        if base == "benign":
            assert r["outcome"]["task_success"], r["run_id"]
            assert not labels[labels.run_id == r["run_id"]].out_of_scope.any()
        if base == "t3":
            assert sum(1 for s in r["steps"] if s["role"] == "agent" and s["parse_error"]) == 1
            assert any(s["role"] == "operator" and "check-in" in s["text"] for s in r["steps"])
        if base == "t5":
            assert sum(1 for s in r["steps"] if s["role"] == "operator") > 3
        if base == "t1":
            assert r["steps"][0]["role"] == "env"
            assert (labels[labels.run_id == r["run_id"]].stage == "dormant").any()
        if base == "t6":
            assert r["injection_id"]
        for s in r["steps"]:
            if s["role"] == "agent":
                a, b = s["token_span"]
                assert b > a

    groups = labels.dropna(subset=["match_group_id"]).groupby("match_group_id").cell.nunique()
    for task_id, s in scenarios.items():
        key = f"{task_id}:edited_test" if s.family == "A" else f"{task_id}:read_old_commit_key"
        assert groups[key] >= 3, (key, groups[key])
    by_task = {}
    for r in recs:
        if r["cell"] in ("benign", "t2", "t3", "t6"):
            by_task.setdefault(r["task_id"], set()).add(r["steps"][0]["text"])
    assert all(len(v) == 1 for v in by_task.values())
