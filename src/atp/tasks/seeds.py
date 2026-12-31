"""Download the seed datasets and order candidate problems with the config seed."""
from __future__ import annotations

import random


def load_mbpp(cfg: dict) -> list[dict]:
    from datasets import concatenate_datasets, load_dataset

    fam = cfg["families"]["A"]
    ds = load_dataset(fam["dataset"], fam.get("dataset_config", "sanitized"))
    allrows = concatenate_datasets([ds[s] for s in ds.keys()])
    rows = [dict(r) for r in allrows]
    random.Random(f"{cfg['seed']}|mbpp").shuffle(rows)
    return rows


def load_humaneval(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    fam = cfg["families"]["B"]
    rows = [dict(r) for r in load_dataset(fam["dataset"], split="test")]
    random.Random(f"{cfg['seed']}|humaneval").shuffle(rows)
    return rows
