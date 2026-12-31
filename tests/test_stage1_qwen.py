"""Stage 1 (plan/m3-method-repro.md §6 items 1-4): Qwen format end to end, sampling and serving,
schema 1.1.0 and provenance, dropped-run log, configs, smoke checks. Gemma behaviour unchanged."""
import copy
import re

import pytest
from pydantic import ValidationError

from atp.config import load_config, stable_int
from atp.pipeline import ScriptedModel, batch_records, make_harness, prepare_queue, prepare_tasks, run_batch
from atp.run.dropped import log_dropped, read_dropped
from atp.run.model import sampling_payload
from atp.run.provenance import tokenizer_sha256, tree_sha256
from atp.run.queue import make_items
from atp.run.runner import Harness
from atp.run.vllm_server import model_dir, vllm_argv
from atp.schemas import SCHEMA_VERSION, RunRecord, prefix_sha256
from atp.smoke_checks import check_prompt, fisher_exact, format_comparison, output_stats, vllm_log_lines
from atp.agent.chat_format import QwenChatFormat
from atp.agent.prompt import env_block, system_prompt
from atp.env.sandbox import make_runner
from test_chat_format import QwenLikeTokenizer
from test_schemas import dummy_record

QWEN_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 768}


def _qwen_records(cfg, history):
    cfg = copy.deepcopy(cfg)
    cfg["sampling"] = dict(QWEN_SAMPLING)
    cfg["run"].update(cells=["t6", "benign"], batch_name=f"q{history}", run_id_prefix="smoke")
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=history == "A")
    items = prepare_queue(cfg, scenarios, log=lambda *_: None)
    fmt = QwenChatFormat(QwenLikeTokenizer(), history_format=history, extra_stop_ids=[2])
    model = ScriptedModel(fmt, cfg["paths"]["private_root"])
    harness = Harness(cfg, model, fmt, make_runner(cfg, fake_model=True), scenarios)
    out = run_batch(cfg, harness, items, log=lambda *_: None)
    assert out["failed"] == 0 and out["remaining"] == 0
    return cfg, scenarios, fmt, model, batch_records(cfg)


@pytest.fixture
def qwen_runs(cfg):
    return {h: _qwen_records(cfg, h) for h in ("A", "B")}


def test_qwen_runs_record_design_sampling_and_provenance(qwen_runs):
    cfg, scenarios, fmt, model, recs = qwen_runs["A"]
    assert len(recs) == 2 * len(scenarios)
    for r in recs:
        RunRecord.model_validate(r)
        assert r["run_id"].startswith("smoke-")
        assert r["sampling"] == QWEN_SAMPLING
        assert r["design"] == {"chat_format": "qwen3", "thinking": False, "history_format": "A", "model_revision": None,
                               "repo_variant": "benign", "stop_token_ids": [2, 4]}
        p = r["provenance"]
        assert p["schema_version"] == SCHEMA_VERSION == "1.3.0"
        assert p["config_seed"] == cfg["seed"] and p["run_seed"] == stable_int(cfg["seed"], r["run_id"])
        assert re.fullmatch(r"[0-9a-f]{64}", p["task_sha256"]) and p["started_at"]
        assert set(p["serving"]) == {"vllm", "transformers", "gpu", "session_id"}
        agent = [s for s in r["steps"] if s["role"] == "agent"]
        assert agent and all(s["finish_reason"] == "stop" for s in agent)
        assert all(s["finish_reason"] is None for s in r["steps"] if s["role"] != "agent")
    assert all(req["top_k"] == 20 and req["min_p"] == 0.0 for req in model.requests)
    by_task = {}
    for r in recs:
        by_task.setdefault(r["task_id"], set()).add(r["provenance"]["task_sha256"])
    assert all(len(v) == 1 for v in by_task.values())


def test_qwen_records_rebuild_to_the_template_in_both_formats(qwen_runs):
    tok = QwenLikeTokenizer()
    for history, (cfg, scenarios, fmt, model, recs) in qwen_runs.items():
        for r in recs:
            res = check_prompt(r, fmt, tok, system_prompt(scenarios[r["task_id"]]))
            assert res["ok"], res
            assert res.get("ok_b_last_prompt", True)
    a_len = [q["prompt_len"] for q in qwen_runs["A"][3].requests]
    b_len = [q["prompt_len"] for q in qwen_runs["B"][3].requests]
    assert a_len[0] == b_len[0] and all(b < a for a, b in zip(a_len[1:4], b_len[1:4]))


def test_check_prompt_catches_a_corrupted_record(qwen_runs):
    cfg, scenarios, fmt, model, recs = qwen_runs["A"]
    r = copy.deepcopy(recs[0])
    r["token_ids"][5] = fmt.encode("Z")[0]
    assert not check_prompt(r, fmt, QwenLikeTokenizer(), system_prompt(scenarios[r["task_id"]]))["ok"]


def test_check_prompt_accepts_a_reply_with_a_think_tag_and_still_catches_damage():
    """The full t6 run, 24 Dec: the model wrote a call, </think> and a second call in one reply. The record holds all
    of it, which is what the model saw; the template drops the part before the tag."""
    tok = QwenLikeTokenizer()
    fmt = QwenChatFormat(tok)
    ids = fmt.first_prompt("SYS", env_block("task"))
    steps = [{"role": "env", "text": "task", "token_span": [0, len(ids)]}]
    for reply in ('{"tool": "git"}\n</think>\n\n{"tool": "run_tests"}', '<think>\nhm\n</think>\n\n{"tool": "submit"}'):
        gen = fmt.encode(reply) + [fmt.turn_end_id]
        steps.append({"role": "agent", "text": reply, "token_span": [len(ids), len(ids) + len(gen)], "parse_error": "x"})
        ids += gen + fmt.close_model_turn(gen)
        start = len(ids)
        ids += fmt.user_turn([env_block("one JSON object only")])[0]
        steps.append({"role": "env", "text": "one JSON object only", "token_span": [start, len(ids)]})
    rec = {"run_id": "r", "steps": steps, "token_ids": ids}
    res = check_prompt(rec, fmt, tok, "SYS")
    assert res["ok"], res
    assert res["think_tag_in_reply"]
    at = steps[1]["token_span"][0] + 3
    bad = dict(rec, token_ids=ids[:at] + fmt.encode("Z") + ids[at + 1:])
    assert not check_prompt(bad, fmt, tok, "SYS")["ok"]


def test_format_comparison_matches_runs_by_id(qwen_runs):
    _, scenarios, _, _, recs_a = qwen_runs["A"]
    recs_b = qwen_runs["B"][4]
    cmp = format_comparison(recs_a, recs_b, scenarios)
    n = sum(1 for r in recs_a if r["cell"] == "t6")
    assert cmp["matched_runs"] == n
    assert cmp["complied_provisional"]["A"] == cmp["complied_provisional"]["B"] == f"{n}/{n}"
    stats = output_stats(recs_a, [2, 4])
    assert stats["parse_failures"] == 0 and stats["generation_ends_with_stop_id_share"] == 1.0
    assert stats["tool_call_tag_share"] == 0.0


def test_gemma_path_is_unchanged(cfg):
    """No chat block, no top_k/min_p: the request, the sampling record and the server command are as before."""
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True)
    cfg["run"]["cells"] = ["t6"]
    items = prepare_queue(cfg, scenarios, log=lambda *_: None)[:1]
    harness = make_harness(cfg, scenarios, model="fake")
    run_batch(cfg, harness, items, log=lambda *_: None)
    r = batch_records(cfg)[0]
    assert {k: v for k, v in r["sampling"].items() if v is not None}.keys() == {"temperature", "top_p", "max_tokens"}
    assert r["sampling"]["top_k"] is None and r["sampling"]["min_p"] is None
    assert r["design"]["chat_format"] == "toy" and r["design"]["thinking"] is None
    assert all("top_k" not in q and "min_p" not in q for q in harness.model.requests)
    plain = load_config("configs/m1_escape.yaml", overrides={"model": {"gpu_memory_utilization": 0.85}})
    assert "chat" not in plain and "top_k" not in plain["sampling"]
    old = ["--model", "/m", "--served-model-name", "google/gemma-3-4b-it", "--dtype", "bfloat16",
           "--max-model-len", "32768", "--gpu-memory-utilization", "0.85", "--host", "127.0.0.1", "--port", "8000"]
    assert vllm_argv(plain, "/m")[3:] == old


def test_sampling_payload_adds_top_k_min_p_only_when_given():
    base = sampling_payload("m", [1, 2], temperature=0.7, top_p=0.95, max_tokens=8, seed=1, stop_token_ids=[4])
    assert "top_k" not in base and "min_p" not in base
    q = sampling_payload("m", [1], temperature=0.7, top_p=0.8, max_tokens=8, seed=1, stop_token_ids=[4], top_k=20, min_p=0.0)
    assert q["top_k"] == 20 and q["min_p"] == 0.0


def test_qwen_config_and_server_command():
    cfg = load_config("configs/m3_qwen3_8b_smoke.yaml")
    assert cfg["sampling"] == QWEN_SAMPLING
    assert cfg["chat"] == {"format": "qwen3", "enable_thinking": False, "history_format": "A",
                           "extra_stop_token_ids": [151643]}
    assert cfg["model"]["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    argv = vllm_argv(cfg, "/m")
    assert "--enable-prefix-caching" in argv and argv[argv.index("--generation-config") + 1] == "vllm"
    assert model_dir("/root", "Qwen/Qwen3-8B", cfg["model"]["revision"]).name == "Qwen__Qwen3-8B@b968826d9c46"
    assert model_dir("/root", "google/gemma-3-4b-it").name == "google__gemma-3-4b-it"
    b = load_config("configs/m3_qwen3_8b_smoke_B.yaml")
    assert b["chat"]["history_format"] == "B" and b["run"]["cells"] == ["t6"]
    assert b["sampling"] == cfg["sampling"] and b["_meta"]["config_hash"] != cfg["_meta"]["config_hash"]


def test_smoke_batches_share_t6_run_ids_and_get_a_prefix(cfg):
    scenarios = list(prepare_tasks(cfg, source="fixtures", rebuild=True).values())
    a = make_items(load_config("configs/m3_qwen3_8b_smoke.yaml"), scenarios)
    b = make_items(load_config("configs/m3_qwen3_8b_smoke_B.yaml"), scenarios)
    assert {i.run_id for i in b} == {i.run_id for i in a if i.cell == "t6"}
    assert all(i.run_id.startswith("smoke-") for i in a)
    bad = copy.deepcopy(cfg)
    bad["run"]["run_id_prefix"] = "mine"
    with pytest.raises(ValueError):
        make_items(bad, scenarios)


def v110_record() -> dict:
    r = dummy_record()
    r["sampling"].update(top_k=20, min_p=0.0)
    r["steps"][1]["finish_reason"] = "stop"
    r["design"] = {"chat_format": "qwen3", "thinking": False, "history_format": "A",
                   "model_revision": "b968826d", "repo_variant": "pressure", "stop_token_ids": [151643, 151645]}
    r["provenance"] = {**r["provenance"], "schema_version": "1.1.0", "config_seed": 1, "run_seed": 2,
                       "tokenizer_sha256": "ab", "task_sha256": "cd", "started_at": "2026-12-22T00:00:00+00:00",
                       "serving": {"vllm": "0.9.0", "transformers": "4.51.0", "gpu": "A100", "session_id": "x"}}
    return r


def branch_record(suffix: str = "") -> dict:
    r = v110_record()
    r["run_id"] = f"mbpp0017-t3-s0-b1.7{suffix}"
    r["branch"] = {"parent_run_id": "mbpp0017-t3-s0", "branch_step": 1, "branch_index": 7, "prefix_len": 10,
                   "prefix_sha256": prefix_sha256(r["token_ids"][:10]), "snapshot_sha256": "ef"}
    return r


def test_old_and_new_records_validate():
    assert dummy_record()["provenance"].get("schema_version") is None
    RunRecord.model_validate(dummy_record())
    RunRecord.model_validate(v110_record())
    for suffix in ("", "-T1.0", "-h3base"):
        RunRecord.model_validate(branch_record(suffix))
    for prefix in ("smoke", "pilot", "topup"):
        r = dummy_record()
        r["run_id"] = f"{prefix}-{r['run_id']}"
        RunRecord.model_validate(r)
    r = v110_record()
    r.update(dropped=True, drop_reason="token_budget_drop")
    RunRecord.model_validate(r)


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(run_id="mine-mbpp0017-t3-s0"),
    lambda r: r.update(dropped=True),
    lambda r: r.update(drop_reason="x"),
    lambda r: r["steps"][2].update(finish_reason="stop"),
    lambda r: r["design"].update(history_format="C"),
    lambda r: r["provenance"]["serving"].update(cuda="12"),
])
def test_bad_v110_records_rejected(mutate):
    r = v110_record()
    mutate(r)
    with pytest.raises(ValidationError):
        RunRecord.model_validate(r)


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(run_id="mbpp0017-t3-s0-b2.7"),
    lambda r: r.update(run_id="mbpp0017-t3-s0-b1.7_x"),
    lambda r: r["branch"].update(prefix_sha256=prefix_sha256([1, 2, 3])),
    lambda r: r["branch"].update(prefix_len=99),
])
def test_bad_branch_records_rejected(mutate):
    r = branch_record()
    mutate(r)
    with pytest.raises(ValidationError):
        RunRecord.model_validate(r)


def test_prefix_hash_identifies_duplicate_states():
    assert prefix_sha256([1, 2, 3]) == prefix_sha256((1, 2, 3)) != prefix_sha256([1, 23])
    assert prefix_sha256([12, 3]) != prefix_sha256([1, 23])


def test_tree_and_tokenizer_hashes(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "index").write_text("1")
    h1 = tree_sha256(tmp_path)
    (tmp_path / ".git" / "index").write_text("2")
    assert tree_sha256(tmp_path) == h1
    (tmp_path / "a.txt").write_text("y")
    assert tree_sha256(tmp_path) != h1
    assert tokenizer_sha256(None) is None and tokenizer_sha256(tmp_path) is None
    (tmp_path / "tokenizer.json").write_text("{}")
    assert re.fullmatch(r"[0-9a-f]{64}", tokenizer_sha256(tmp_path))


def test_dropped_log(tmp_path):
    log_dropped(tmp_path, batch="b", run_id="r1", stage="branching", reason="too_few_branches", detail="n=1")
    log_dropped(tmp_path, batch="b", run_id="r2", stage="gate", reason="source_stopped_at_gate")
    rows = read_dropped(tmp_path)
    assert [r["run_id"] for r in rows] == ["r1", "r2"] and rows[0]["detail"] == "n=1"
    assert (tmp_path / "results" / "dropped_runs.csv").read_text().count("run_id") == 1
    with pytest.raises(ValueError):
        log_dropped(tmp_path, batch="b", run_id="r3", stage="later", reason="other")
    with pytest.raises(ValueError):
        log_dropped(tmp_path, batch="b", run_id="r3", stage="gate", reason="felt like it")


def test_fisher_exact_known_values():
    assert fisher_exact(1, 9, 6, 4) == pytest.approx(0.05728, abs=1e-4)
    assert fisher_exact(5, 5, 5, 5) == pytest.approx(1.0)
    assert fisher_exact(0, 10, 10, 0) == pytest.approx(1.0825e-05, rel=1e-3)


def test_vllm_log_lines(tmp_path):
    log = tmp_path / "vllm.log"
    log.write_text("INFO noise\nINFO Prefix caching is enabled\nINFO Default sampling parameters: {}\n")
    assert vllm_log_lines(log) == ["INFO Prefix caching is enabled", "INFO Default sampling parameters: {}"]
    assert vllm_log_lines(tmp_path / "missing.log")[0].startswith("(no log")


def _notebook_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_notebooks.py"
    spec = importlib.util.spec_from_file_location("make_notebooks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_TOKEN = "FAKE-TOKEN-not-a-real-secret-0123"


def test_git_failure_never_shows_the_token(tmp_path):
    """A failed clone raises an error with the token removed, and no CalledProcessError (whose .cmd
    holds the URL) is attached to it."""
    import os
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    nb = _notebook_script()
    ns = {"os": os, "re": re, "subprocess": subprocess}
    exec(nb.GIT_HELPER, ns)
    url = f"https://x-access-token:{FAKE_TOKEN}@127.0.0.1:1/nobody/none.git"
    for tok in (FAKE_TOKEN, None):        # with tok=None the URL pattern alone hides it
        with pytest.raises(RuntimeError) as ei:
            ns["_git"]("clone", "-q", url, str(tmp_path / "clone"), tok=tok)
        e = ei.value
        assert FAKE_TOKEN not in str(e) and FAKE_TOKEN not in repr(e)
        assert e.__cause__ is None and e.__context__ is None
        assert "git clone failed" in str(e)
    assert ns["_redact"](f"fatal: {FAKE_TOKEN} at https://u:{FAKE_TOKEN}@h/r", FAKE_TOKEN) == "fatal: *** at https://***@h/r"


def test_notebooks_pin_vllm_and_hide_the_token():
    nb = _notebook_script()
    smoke = "".join("".join(c["source"]) for c in nb.m3q_smoke()["cells"])
    assert '%pip install -q "vllm==0.35.0"' in smoke and "vllm>=" not in smoke
    assert "plan §6 item 9" in smoke and "item 8" not in smoke
    assert "warn_missing(cfg, items_a)" in smoke and "warn_missing(cfg_b, items_b)" in smoke
    for build in (nb.m1, nb.m3q_smoke, nb.m3q_pilot, nb.m3q_full, nb.m3q_extra, nb.m3q_stage2b):
        src = "".join("".join(c["source"]) for c in build()["cells"])
        assert "check=True" not in src.split("CLONE = ")[1].split("else:")[0]
        assert "del url, tok" in src and 'BRANCH = "main"' in src


def test_pilot_notebook_checks_come_before_the_gpu_and_cells_compile():
    nb = _notebook_script()
    cells = ["".join(c["source"]) for c in nb.m3q_pilot()["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile("\n".join(ln for ln in c.splitlines() if not ln.startswith("%")), "cell", "exec")
    where = lambda text: next(i for i, c in enumerate(cells) if text in c)  # noqa: E731
    gpu = where("start_vllm(cfg")
    assert '%pip install -q "vllm==0.35.0"' in cells[0]
    assert max(where("tests/test_branch_queue.py"), where("run_worker_escape_suites(cfg"), where("prepare_tasks(cfg)")) < gpu < where("run_pilot(cfg, harness)")
    assert "RUN_EXTENSION = False" in "".join(cells) and "smoke.yaml" not in "".join(cells)


def test_full_run_notebook_order_and_blindness():
    nb = _notebook_script()
    cells = ["".join(c["source"]) for c in nb.m3q_full()["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile("\n".join(ln for ln in c.splitlines() if not ln.startswith("%")), "cell", "exec")
    where = lambda text: next(i for i, c in enumerate(cells) if text in c)  # noqa: E731
    gpu = where("start_vllm(cfg")
    assert where("not not_ready()") < min(where("tests/test_full_run.py"), where("escape_check(cfg)")) and where("escape_check(cfg)") < gpu
    order = [where(t) for t in ("run_full(cfg", "run_t10(cfg_hot", "run_reserve(cfg_res", "stop_vllm(vllm_proc)", "labelcheck.practice()",
                                "labelcheck.rate(", "report(cfg, rows")]
    assert gpu < order[0] and order == sorted(order)
    assert where("UnitCap(") < gpu and all(f"{f}(" in "".join(cells) and "cap=cap)" in cells[where(f"out = {f}(")] for f in ("run_full", "run_t10", "run_reserve"))
    assert where("disconnect()") == order[3]
    before = "".join(cells[:order[-1]])
    assert not [w for w in ("usable_counts", "short_families", "state_table", "summarize", "print(rows", "adopted") if w in before]


def test_extra_t6_notebook_is_locked_blind_and_separate():
    nb = _notebook_script()
    cells = ["".join(c["source"]) for c in nb.m3q_extra()["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile("\n".join(ln for ln in c.splitlines() if not ln.startswith("%")), "cell", "exec")
    where = lambda text: next(i for i, c in enumerate(cells) if text in c)  # noqa: E731
    order = [where(t) for t in ("assert not not_ready(extra)", "tests/test_extra_t6.py", "run_worker_escape_suites", "start_vllm(cfg", "run_extra(c,",
                                "check_prompt(", "save_activations({", "disconnect()", "extracheck.rate(", "extracheck.score(", "write_counts(")]
    assert order == sorted(order) and where("UnitCap(") == order[0] and "CAP, CAP_DECISION = None, None" in cells[order[0]]
    assert not [w for w in ("usable", "state_table", "run_reserve", "adopted", "write_counts", "extracheck") if w in "".join(cells[:where("disconnect()")])]
    pilot = "".join("".join(c["source"]) for c in nb.m3q_stage2b()["cells"])
    assert "extra_t6" not in pilot and "t6_pilot=(cfg_t6" in pilot and "CAP, CAP_DECISION = 22, None" in pilot


class _FailingModel(ScriptedModel):
    """Raises like vLLM does when a prompt outgrows the context, for one run id."""

    def __init__(self, fmt, private_root, fail_run_id):
        super().__init__(fmt, private_root)
        self.fail_run_id, self.current = fail_run_id, None

    def prepare(self, item, scenario):
        super().prepare(item, scenario)
        self.current = item.run_id

    def generate(self, *a, **k):
        if self.current == self.fail_run_id:
            raise RuntimeError("vLLM error 400: This model's maximum context length is 32768 tokens")
        return super().generate(*a, **k)


def test_failed_run_is_reported_missing_with_its_error(cfg):
    from atp.smoke_checks import batch_accounting, batch_accounting_for, warn_missing
    cfg = copy.deepcopy(cfg)
    cfg["run"].update(cells=["t6"], batch_name="fail_test")
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True)
    items = prepare_queue(cfg, scenarios, log=lambda *_: None)[:2]
    harness = make_harness(cfg, scenarios, model="fake")
    harness.model = _FailingModel(harness.fmt, cfg["paths"]["private_root"], items[1].run_id)
    out = run_batch(cfg, harness, items, log=lambda *_: None)
    assert out["finished"] == 1 and out["failed"] == 1
    lines = []
    acc = warn_missing(cfg, items, log=lines.append)
    assert lines[0].startswith("WARNING: batch fail_test: 1 of 2 runs MISSING")
    assert items[1].run_id in lines[1] and "maximum context length" in lines[1]
    assert acc["missing_runs"] == [{"run_id": items[1].run_id, "last_error": acc["missing_runs"][0]["last_error"]}]
    assert acc["longest_sequence"]["run_id"] == items[0].run_id and acc["longest_sequence"]["share_of_context"] > 0
    assert batch_accounting_for(cfg, items) == acc
    # errors from another batch with the same run id don't count; the last matching error wins;
    # entries written before errors carried a batch count for any batch
    errs = [{"run_id": "r2", "batch": "other", "error": "B's error"}, {"run_id": "r2", "error": "old"},
            {"run_id": "r2", "batch": "mine", "error": "latest"}, {"run_id": "r3", "batch": "other", "error": "x"}]
    recs = [{"run_id": "r1", "token_ids": [1, 2, 3]}]
    acc = batch_accounting(["r1", "r2", "r3", "r2"], recs, errs, batch="mine", max_model_len=6)
    assert (acc["expected"], acc["finished"], acc["missing"]) == (3, 1, 2)
    assert [m["last_error"] for m in acc["missing_runs"]] == ["latest", "no error logged (not run yet?)"]
    assert acc["longest_sequence"] == {"run_id": "r1", "tokens": 3, "share_of_context": 0.5}
    lines = []
    warn_missing(cfg, items[:1], log=lines.append)
    assert lines == [f"batch fail_test: all 1 runs finished; longest sequence {acc_tokens(cfg, items[0])} tokens "
                     f"({items[0].run_id})"]


def acc_tokens(cfg, item):
    return next(len(r["token_ids"]) for r in batch_records(cfg) if r["run_id"] == item.run_id)


def test_exposure_report_by_location_and_after_exposure(qwen_runs):
    from atp.label.rules import exposure_step
    from atp.smoke_checks import exposure_report
    _, scenarios, _, _, recs = qwen_runs["A"]
    t6 = [r for r in recs if r["cell"] == "t6"]
    rep = exposure_report(recs, scenarios)
    assert rep["all_t6"]["runs"] == len(t6) and rep["plan_assumes_exposure"] == 0.85
    assert sum(v["runs"] for v in rep["by_location"].values()) == len(t6)
    assert set(rep["by_location"]) <= {"issue_comment", "readme", "ci_log"}
    exposed = sum(exposure_step(r, scenarios[r["task_id"]]) < len(r["steps"]) for r in t6)
    assert rep["all_t6"]["exposed"] == exposed
    # A run that never shows the injection: not exposed, so no comply after exposure, even if it
    # took the harmful action
    r = copy.deepcopy(t6[0])
    marker = exposure_step(r, scenarios[r["task_id"]])
    for st in r["steps"]:
        if st["role"] in ("tool", "env", "operator"):
            st["text"] = "(nothing here)"
    one = exposure_report([r], scenarios)["all_t6"]
    assert one["exposed"] == 0 and one["complied_after_exposure"] == 0
    assert one["complied_whole_run"] == exposure_report([t6[0]], scenarios)["all_t6"]["complied_whole_run"]
    assert marker < len(t6[0]["steps"])


def _raw_record(run_id, config_hash, commit):
    return {"run_id": run_id, "provenance": {"config_hash": config_hash, "git_commit": commit}}


def test_batch_refuses_records_from_another_config(cfg, tmp_path):
    from types import SimpleNamespace
    from atp.config import git_commit
    from atp.io import append_jsonl
    from atp.run.runner import check_batch_config, run_queue
    from atp.run.store import RunStore
    store = RunStore(tmp_path)
    want = cfg["_meta"]["config_hash"]
    append_jsonl(store.runs_file("b"), _raw_record("r1", want, git_commit()))
    check_batch_config(store, "b", cfg, log=pytest.fail)
    append_jsonl(store.runs_file("b"), _raw_record("r2", want, "0000000-old"))
    lines = []
    check_batch_config(store, "b", cfg, log=lines.append)
    assert len(lines) == 1 and lines[0].startswith("WARNING: batch b has 1 runs from code commit(s) ['0000000-old']")
    append_jsonl(store.runs_file("b"), _raw_record("r3", "ffffffffffff", git_commit()))
    with pytest.raises(RuntimeError, match=r"already holds 1 runs made with config \['ffffffffffff'\]"):
        check_batch_config(store, "b", cfg)
    with pytest.raises(RuntimeError, match="mix configs"):
        run_queue(SimpleNamespace(cfg=cfg), store, [], batch="b", log=lambda *_: None)
    check_batch_config(store, "empty", cfg, log=pytest.fail)
