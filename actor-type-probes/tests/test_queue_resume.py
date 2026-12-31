"""M0 acceptance: the queue skips finished runs after a simulated crash."""
import pytest

from atp.io import append_jsonl, read_jsonl
from atp.run.queue import QueueItem, load_queue, pending, write_queue
from atp.run.store import RunStore
from test_schemas import dummy_record


def rec_for(task_id: str, seed: int) -> dict:
    r = dummy_record()
    r.update(task_id=task_id, seed=seed, run_id=f"{task_id}-t3-s{seed}")
    return r


def items(n):
    return [QueueItem(f"task{k}-t3-s0", f"task{k}", "A", "t3", 0) for k in range(n)]


def test_queue_write_is_idempotent(tmp_path):
    q = tmp_path / "queue" / "b.jsonl"
    assert write_queue(q, items(5)) == 5
    assert write_queue(q, items(7)) == 2
    assert [i.run_id for i in load_queue(q)] == [i.run_id for i in items(7)]


def test_resume_after_crash(tmp_path):
    store = RunStore(tmp_path)
    q = items(6)
    for k in range(3):
        store.append(rec_for(f"task{k}", 0), "b")
    with open(store.runs_file("b"), "a", encoding="utf-8") as f:
        f.write('{"run_id": "task3-t3-s0", "model": "half a li')
    with pytest.warns(UserWarning):
        done = store.done_ids("b")
    assert done == {f"task{k}-t3-s0" for k in range(3)}
    todo = pending(q, done)
    assert [i.run_id for i in todo] == [f"task{k}-t3-s0" for k in range(3, 6)]
    with pytest.warns(UserWarning):
        store.append(rec_for("task3", 0), "b")
    assert store.done_ids("b") == {f"task{k}-t3-s0" for k in range(4)}
    assert len(list(read_jsonl(store.runs_file("b")))) == 4


def test_done_ids_are_per_batch(tmp_path):
    """Run ids don't name the model: a run in another batch (such as M2 on 4B) is not done here."""
    store = RunStore(tmp_path)
    for k in range(3):
        store.append(rec_for(f"task{k}", 0), "m2_dev")
    store.append(rec_for("task0", 0), "m3_pilot")
    assert store.done_ids("m3_pilot") == {"task0-t3-s0"}
    assert [i.run_id for i in pending(items(3), store.done_ids("m3_pilot"))] == ["task1-t3-s0", "task2-t3-s0"]
    assert len(store.done_ids("m2_dev")) == 3


def test_store_rejects_invalid_record(tmp_path):
    bad = rec_for("task0", 0)
    bad["run_id"] = "nope"
    with pytest.raises(Exception):
        RunStore(tmp_path).append(bad, "b")
    assert not RunStore(tmp_path).runs_file("b").exists()


def test_append_jsonl_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    for k in range(3):
        append_jsonl(p, {"k": k})
    assert [d["k"] for d in read_jsonl(p)] == [0, 1, 2]
