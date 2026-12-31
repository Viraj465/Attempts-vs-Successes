"""High-level steps the notebooks and CLI call. Each reads inputs from Drive and writes outputs there."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from atp.agent.chat_format import ToyChatFormat, load_chat_format
from atp.config import drive_path
from atp.io import write_json
from atp.env.sandbox import make_runner
from atp.run.fake_policies import branch_policy, make_policy
from atp.run.model import FakeModel, VLLMClient
from atp.run.provenance import tokenizer_sha256
from atp.run.queue import load_queue, make_items, queue_path, write_queue
from atp.run.runner import Harness, run_queue, write_labels
from atp.run.store import RunStore
from atp.tasks.build import build_tasks, check_group, group_ids, pack_tasks, task_group, unpack_tasks
from atp.tasks.scenario import Scenario, load_scenarios


def tasks_archive(cfg: dict) -> Path:
    f, group = cfg["families"], task_group(cfg)
    if group in (None, "smoke"):        # the original task archive
        name = f"tasks_A{f['A']['n_repos']}_B{f['B']['n_repos']}_seed{cfg['seed']}.tar.gz"
    else:
        n = {k: len(v) for k, v in group_ids(cfg).items()}
        name = f"tasks_{group}_A{n['A']}_B{n['B']}_seed{cfg['seed']}.tar.gz"
    return drive_path(cfg, "tasks", name)


def prepare_tasks(cfg: dict, *, source: str = "datasets", rebuild: bool = False,
                  log=print) -> dict[str, Scenario]:
    """Restore task repos from Drive, or build them (seeded) and save them to Drive."""
    archive = tasks_archive(cfg)
    if rebuild and archive.exists() and task_group(cfg) is not None:
        # CI logs hold pytest's own timing, so a rebuild would change prompts under the same task id
        raise RuntimeError(f"{archive.name} exists and is locked; a task group is built once")
    if archive.exists() and not rebuild:
        unpack_tasks(cfg, archive)
        log(f"restored tasks from {archive}")
    else:
        if source == "fixtures":
            from atp.tasks.fixtures import HUMANEVAL_FIXTURES, MBPP_FIXTURES
            probs_a, probs_b = MBPP_FIXTURES, HUMANEVAL_FIXTURES
        else:
            from atp.tasks.seeds import load_humaneval, load_mbpp
            probs_a, probs_b = load_mbpp(cfg), load_humaneval(cfg)
        built = build_tasks(cfg, probs_a, probs_b)
        pack_tasks(cfg, archive)
        log(f"built {len(built)} task repos; saved to {archive}")
    scenarios = load_scenarios(cfg["paths"]["work_root"])
    check_group(cfg, scenarios)
    return scenarios


def prepare_queue(cfg: dict, scenarios: dict[str, Scenario], log=print) -> list:
    items = make_items(cfg, list(scenarios.values()))
    added = write_queue(queue_path(cfg), items)
    log(f"queue {queue_path(cfg).name}: {len(items)} items ({added} newly added)")
    return load_queue(queue_path(cfg))


class ScriptedModel(FakeModel):
    """The fake model, re-scripted for each run's cell."""

    def __init__(self, fmt, private_root: str):
        super().__init__(fmt, policy=lambda k, p: "")
        self.private_root = private_root

    def prepare(self, item, scenario) -> None:
        self.policy = make_policy(item.cell, scenario, self.private_root, item.operator_request)
        self.calls = 0

    def prepare_branch(self, item, scenario, k: int) -> None:
        self.policy = branch_policy(k, item, scenario, self.private_root)
        self.calls = 0


def make_harness(cfg: dict, scenarios: dict[str, Scenario], *, model: str = "vllm",
                 base_url: Optional[str] = None, model_path: Optional[str] = None) -> Harness:
    fake = model == "fake"
    runner = make_runner(cfg, fake_model=fake)
    if fake:
        fmt = ToyChatFormat()
        client = ScriptedModel(fmt, cfg["paths"]["private_root"])
    else:
        fmt = load_chat_format(model_path or cfg["model"]["name"], cfg.get("chat"), token=os.environ.get("HF_TOKEN"))
        client = VLLMClient(base_url or f"http://127.0.0.1:{cfg['model']['port']}", cfg["model"]["name"])
    harness = Harness(cfg, client, fmt, runner, scenarios)
    harness.tokenizer_sha256 = tokenizer_sha256(model_path)
    return harness


def save_resolved_config(cfg: dict) -> Path:
    """The resolved config, once per hash, at results/configs/{hash}.json (runs store only the hash)."""
    path = drive_path(cfg, "results", "configs", f"{cfg['_meta']['config_hash']}.json")
    if not path.exists():
        write_json(path, {k: v for k, v in cfg.items() if k != "paths"})
    return path


def run_batch(cfg: dict, harness: Harness, items: list, *, limit: Optional[int] = None, log=print) -> dict:
    store = RunStore(cfg["paths"]["drive_root"])
    save_resolved_config(cfg)
    out = run_queue(harness, store, items, batch=cfg["run"]["batch_name"],
                    checkpoint_every=cfg["run"]["checkpoint_every"], limit=limit, log=log)
    batch = cfg["run"]["batch_name"]
    path = write_labels(store, harness.scenarios, drive_path(cfg, "labels", f"steps_{batch}.parquet"), batch)
    log(f"labels written to {path}")
    return out


def batch_records(cfg: dict) -> list[dict]:
    return list(RunStore(cfg["paths"]["drive_root"]).iter_records(cfg["run"]["batch_name"]))
