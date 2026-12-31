"""Saving activations: the replay check, what is read and where, the files, and the start lock. Fake runs and a tiny
random Qwen3 only. The model tests need torch and transformers and are skipped without them."""
import copy
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

from atp.agent.prompt import system_prompt
from atp.capture import capture as cap
from atp.capture.replay import OFFSETS, ReplayError, check_replay, read_points, rebuild
from atp.config import load_config
from atp.label.t6 import _offset
from atp.pipeline import make_harness, prepare_tasks
from atp.run.branch_queue import branch_batch, run_states
from atp.run.states import StateSpec
from atp.run.store import RunStore
from conftest import IS_LINUX_ROOT

QUIET = dict(log=lambda *_: None)


class ToyReader:
    """A stand-in model: its value is a hash of every token it is given, so it shows if anything after the read point went in."""
    layers, info = [3, 7], {"dtype": "toy"}

    def __init__(self):
        self.seen = []

    def read_last(self, prefix, next_tokens=()):
        self.seen.append(tuple(prefix))
        x = np.array([np.random.default_rng([n, *prefix]).standard_normal(5) for n in self.layers])
        return x.astype(np.float32), np.zeros(len(next_tokens), int)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Two states with 3 branches each from the scripted fake model, made once for the whole file."""
    # as root on Linux the sandbox needs a folder outside /tmp (conftest.base_dir)
    root = Path(os.environ.get("ATP_TEST_ROOT", "/srv/atp_test")) / uuid.uuid4().hex[:8] if IS_LINUX_ROOT else tmp_path_factory.mktemp("cap")
    root.mkdir(parents=True, exist_ok=True)
    if IS_LINUX_ROOT:
        os.chmod(root.parent, 0o711)
    cfg = load_config("configs/smoke.yaml", overrides={
        "paths": {k: str(root / k) for k in ("drive_root", "work_root", "private_root")}, "run": {"batch_name": "cap", "workers": 2}})
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True, **QUIET)
    first = {}
    for s in scenarios.values():
        first.setdefault(s.family, s.task_id)
    harness = make_harness(cfg, scenarios, model="fake")
    run_states(cfg, harness, [StateSpec("pilot", "A", first["A"], 0), StateSpec("pilot", "B", first["B"], 1)], k=3, **QUIET)
    store = RunStore(cfg["paths"]["drive_root"])
    recs = list(store.iter_records(branch_batch("cap")))
    assert len(recs) == 6
    yield dict(records=recs, parents={r["run_id"]: r for r in store.iter_records("cap")}, fmt=harness.fmt,
               systems={t: system_prompt(s) for t, s in scenarios.items()}, scenarios=scenarios)
    if IS_LINUX_ROOT:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def runs(made, tmp_path):
    return {**made, "records": copy.deepcopy(made["records"]), "drive": tmp_path / "drive"}


@pytest.fixture
def allowed(tmp_path):
    p = tmp_path / "ready.json"
    p.write_text(json.dumps({"t6_activations_and_probes": {"probe_choice_locked": "yes"}}))
    return p


def _capture(runs, reader, ready, **kw):
    rev = runs["records"][0]["design"]["model_revision"]
    return cap.capture_batch(runs["records"], reader, drive_root=runs["drive"], batch="cap", fmt=runs["fmt"], systems=runs["systems"],
                             parents=runs["parents"], model_revision=rev, ready_file=ready, **{**QUIET, **kw})


def test_replay_gives_the_same_tokens_and_the_same_read_positions(runs):
    for r in runs["records"]:
        ids, reads = rebuild(r, runs["fmt"], runs["systems"][r["task_id"]])
        assert ids == r["token_ids"]
        got = check_replay(r, runs["fmt"], runs["systems"][r["task_id"]], runs["parents"][r["branch"]["parent_run_id"]])
        agent = [s for s in r["steps"][r["branch"]["branch_step"]:] if s["role"] == "agent"]
        for j, p in got["points"].items():
            assert p + 1 == agent[j]["token_span"][0]
            assert _offset(r["steps"], r["branch"]["branch_step"], agent[j]["i"]) == j
            assert p in reads
        assert got["points"][0] == r["branch"]["prefix_len"] - 1
        assert list(got["points"]) == [j for j in OFFSETS if j < len(agent)]


@pytest.mark.parametrize("damage", ["token", "span", "text", "tool_text", "prefix", "parent", "format_b"])
def test_replay_check_notices_damage(runs, damage):
    r = copy.deepcopy(runs["records"][0])
    parent = copy.deepcopy(runs["parents"][r["branch"]["parent_run_id"]])
    agent = [s for s in r["steps"] if s["role"] == "agent"][-1]
    a, b = agent["token_span"]
    if damage == "token":
        r["token_ids"][a - 1] += 1
    elif damage == "span":
        agent["token_span"] = [a + 1, b]
    elif damage == "text":
        agent["text"] += "x"
    elif damage == "tool_text":
        next(s for s in r["steps"] if s["role"] == "tool")["text"] += "x"
    elif damage == "prefix":
        r["branch"]["prefix_len"] -= 1
    elif damage == "parent":
        parent["token_ids"][3] += 1
    else:
        r["design"]["history_format"] = "B"
    with pytest.raises(ReplayError):
        check_replay(r, runs["fmt"], runs["systems"][r["task_id"]], parent)


def test_saved_files_resume_and_hold_no_label(runs, allowed):
    first = ToyReader()
    calls = iter([False, True])
    out = _capture(runs, first, allowed, should_stop=lambda: next(calls))
    assert out == {"states": 2, "saved": 1, "already_there": 0, "left": 1}
    second = ToyReader()
    assert _capture(runs, second, allowed) == {"states": 2, "saved": 1, "already_there": 1, "left": 0}
    prefixes = {(r["branch"]["prefix_sha256"], tuple(r["token_ids"][:p + 1])) for r in runs["records"] for p in read_points(r).values()}
    seen = first.seen + second.seen
    assert len(seen) == len(set(seen)) == len(prefixes) and set(seen) == {p for _, p in prefixes}
    by_id = {r["run_id"]: r for r in runs["records"]}
    for state in {r["branch"]["prefix_sha256"] for r in runs["records"]}:
        path = cap.state_file(runs["drive"], "cap", state)
        x, ranks, meta = cap.load_state(path)
        assert x.shape == (3, 7, 2, 5) and x.dtype == np.float32 and cap.offset0_spread(x) == 0
        for i, rid in enumerate(meta["run_ids"]):
            pts = read_points(by_id[rid])
            for j in OFFSETS:
                if j in pts:
                    want = ToyReader().read_last(by_id[rid]["token_ids"][:pts[j] + 1])[0]
                    assert np.array_equal(x[i, j], want) and ranks[i, j] == 0 and meta["positions"][i][j] == pts[j]
                else:
                    assert np.isnan(x[i, j]).all() and ranks[i, j] == -1 and meta["positions"][i][j] == -1
        assert not any(w in json.dumps(meta) for w in ("adopt", "effective", "success", "dropped", "stop_reason"))
    rep = cap.report(runs["drive"], "cap")
    assert rep["states"] == 2 and rep["branches"] == 6 and rep["same_model"] and rep["largest_offset0_spread"] == 0


class LengthReader(ToyReader):
    """Adds what bfloat16 does: a trace of the length of the whole input."""

    def read_last(self, prefix, next_tokens=()):
        x, k = super().read_last(prefix, next_tokens)
        return x + np.float32(1e-3 * len(prefix)), k


def test_no_value_says_how_long_a_branch_became(runs):
    """Two branches with the same start get the same numbers, although one of them ran on for longer."""
    r = max(runs["records"], key=lambda r: len(read_points(r)))
    short, j = copy.deepcopy(r), max(read_points(r))
    end = [s["i"] for s in r["steps"][r["branch"]["branch_step"]:] if s["role"] == "agent"][j]
    short["steps"], short["token_ids"] = short["steps"][:end], r["token_ids"][:read_points(r)[j] - 1]
    path = runs["drive"] / "x.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(cap.capture_state("s", [r, short], LengthReader()))
    x, _, meta = cap.load_state(path)
    assert j >= 1 and np.array_equal(x[0, :j], x[1, :j]) and np.isnan(x[1, j]).all() and np.isfinite(x[0, j]).all()
    assert "one per distinct prefix" in meta["passes"]


def test_a_file_of_the_old_capture_is_not_reused(runs, allowed):
    _capture(runs, ToyReader(), allowed)
    path = next((runs["drive"] / "activations" / "cap").glob("*.npz"))
    x, ranks, meta = cap.load_state(path)
    np.savez(path, x=x, ranks=ranks, meta=np.array(json.dumps({k: v for k, v in meta.items() if k != "passes"})))
    with pytest.raises(RuntimeError, match="passes"):
        _capture(runs, ToyReader(), allowed)


def test_saved_file_of_another_setup_is_not_reused(runs, allowed):
    _capture(runs, ToyReader(), allowed)
    other = ToyReader()
    other.layers = [3, 8]
    with pytest.raises(RuntimeError, match="layers"):
        _capture(runs, other, allowed)
    runs["records"][0]["design"]["model_revision"] = "another"
    with pytest.raises(RuntimeError, match="revision"):
        _capture(runs, ToyReader(), allowed)


def test_evidence_tasks_are_refused_whatever_the_batch_is_called(runs):
    groups = json.loads(cap.TASK_GROUPS_FILE.read_text(encoding="utf-8"))["groups"]
    rec = lambda t: {"task_id": t}  # noqa: E731
    cap.check_allowed([rec(t) for g in ("smoke", "pilot") for ids in groups[g].values() for t in ids])
    for g in ("evidence", "reserve"):
        for t in (groups[g]["A"][0], groups[g]["B"][-1]):
            with pytest.raises(RuntimeError, match="probe_choice_locked"):
                cap.check_allowed([rec(groups["pilot"]["A"][0]), rec(t)])
    reader = ToyReader()
    with pytest.raises(RuntimeError, match="no activation of evidence tasks"):
        _capture(runs, reader, cap.READY_FILE)
    assert not reader.seen and not (runs["drive"] / "activations").exists()


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    torch.manual_seed(0)
    conf = tf.Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, max_position_embeddings=512)
    return tf.Qwen3ForCausalLM(conf).eval()


def test_reader_matches_the_models_own_hidden_states(tiny):
    import torch
    from atp.capture.reader import HFReader

    ids = np.random.default_rng(0).integers(0, 300, 90).tolist()
    r = HFReader(tiny, [1, 3, 4])
    hooks = lambda: [list(b._forward_hooks) for b in tiny.model.layers]  # noqa: E731
    before = hooks()
    at = (10, 40, 88)
    read = lambda: [r.read_last(ids[:p + 1], [ids[p + 1], None]) for p in at]  # noqa: E731
    got = read()
    assert hooks() == before
    with torch.no_grad():
        out = tiny(input_ids=torch.tensor([ids]), output_hidden_states=True)
    for k, layer in enumerate(r.layers):
        for (x, _), p in zip(got, at):
            assert np.allclose(x[k], out.hidden_states[layer][0, p].numpy(), atol=1e-5)
    for (_, ranks), p in zip(got, at):
        assert ranks.tolist() == [int((out.logits[0, p] > out.logits[0, p, ids[p + 1]]).sum()), -1]
    # transformers 5 leaves hooks of its own after output_hidden_states=True: the reader neither touches them nor is changed by them
    before = hooks()
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(read(), got)) and hooks() == before
    with pytest.raises(IndexError):
        r.read_last([300])
    assert hooks() == before
    with pytest.raises(ValueError):
        r.read_last([])


def test_layer_n_is_the_stream_after_block_n_counted_from_1():
    """Blocks that each add their own number: after block N the stream is 1 + 2 + ... + N. Needs no transformers."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from atp.capture.reader import LAYERS, HFReader

    class Block(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x):
            return (x + self.n,)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList(Block(n) for n in range(1, 37))
            self.config, self.dtype, self.device = SimpleNamespace(_attn_implementation="toy"), torch.float32, "cpu"

        def forward(self, input_ids, use_cache, logits_to_keep):
            x = torch.zeros(1, input_ids.shape[1], 2)
            for b in self.model.layers:
                x = b(x)[0]
            return SimpleNamespace(logits=torch.zeros(1, logits_to_keep, 9))

    assert LAYERS == (12, 18, 24, 30)
    r = HFReader(Toy(), LAYERS)
    assert r.read_last([1, 2, 3])[0].tolist() == [[n * (n + 1) / 2] * 2 for n in (12, 18, 24, 30)]
    assert "after block N" in r.info["layer_numbering"]
    assert HFReader(Toy(), [1, 36]).read_last([1])[0][:, 0].tolist() == [1, 666]


def test_the_reader_wants_sensible_layers(tiny):
    from atp.capture.reader import HFReader

    for bad in ([], [0], [6], [2, 1]):
        with pytest.raises(ValueError):
            HFReader(tiny, bad)


def test_wrong_model_is_noticed_by_the_token_ranks(tiny):
    """Tokens the model itself would write rank in its top 20; random ones mostly don't."""
    import torch
    from atp.capture.reader import HFReader

    ids = [1, 2, 3]
    with torch.no_grad():
        for _ in range(30):
            ids.append(int(tiny(input_ids=torch.tensor([ids])).logits[0, -1].topk(20).indices[len(ids) % 20]))
    r = HFReader(tiny, [1])
    ranks = lambda ids, first: np.array([r.read_last(ids[:p + 1], [ids[p + 1]])[1][0] for p in range(first, len(ids) - 1)])  # noqa: E731
    assert (ranks(ids, 2) < cap.TOP_K).all()
    other = np.random.default_rng(2).integers(0, 300, 200).tolist()
    assert (ranks(other, 0) < cap.TOP_K).mean() < 0.3
