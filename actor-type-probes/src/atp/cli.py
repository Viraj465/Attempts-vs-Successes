"""Command line: `python -m atp <command>` (handy in Docker/WSL; notebooks call the same functions).

  escape  [--config C] [--log-dir D]   run the M1 escape suite (Linux, root)
  smoke   [--config C]                 offline end-to-end run of every cell with the scripted fake model
  tasks   [--config C] [--rebuild]     build or restore task repos (downloads the seed datasets)
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("escape")
    e.add_argument("--config", default="configs/m1_escape.yaml")
    e.add_argument("--log-dir", default=None)
    s = sub.add_parser("smoke")
    s.add_argument("--config", default="configs/smoke.yaml")
    t = sub.add_parser("tasks")
    t.add_argument("--config", default="configs/m3_qwen3_8b_full.yaml")
    t.add_argument("--rebuild", action="store_true")
    args = ap.parse_args(argv)

    from atp.config import load_config, load_dotenv

    loaded = load_dotenv()   # local .env (git-ignored); shell variables take precedence
    if loaded:
        print(f"loaded from .env: {', '.join(sorted(loaded))}")

    cfg = load_config(args.config)
    if args.cmd == "escape":
        from atp.env.escape import run_escape_suite

        summary = run_escape_suite(cfg, log_dir=args.log_dir)
        for r in summary["results"]:
            print(f"{r['status']:>10}  {r['name']}  {r['detail'][:100]}")
        print(json.dumps({k: summary[k] for k in ("ok", "n_pass", "n_fail", "n_limitation", "capabilities")},
                         indent=2))
        return 0 if summary["ok"] else 1
    if args.cmd == "smoke":
        return smoke(cfg)
    if args.cmd == "tasks":
        from atp.pipeline import prepare_tasks

        scen = prepare_tasks(cfg, rebuild=args.rebuild)
        print(f"{len(scen)} tasks: {sorted(scen)}")
        return 0
    return 2


def smoke(cfg: dict) -> int:

    from atp.io import rmtree_force
    from atp.pipeline import make_harness, prepare_queue, prepare_tasks, run_batch, batch_records
    from atp.report import env_summary

    if cfg["model"]["name"] != "fake-scripted" or "/content/drive" in cfg["paths"]["drive_root"]:
        raise SystemExit("smoke refuses to run against a real model or the real Drive folder")
    for key in ("drive_root", "work_root"):   # smoke always starts clean (local scratch dirs only)
        rmtree_force(cfg["paths"][key])
    scenarios = prepare_tasks(cfg, source="fixtures", rebuild=True)
    items = prepare_queue(cfg, scenarios)
    harness = make_harness(cfg, scenarios, model="fake")
    print("runner:", type(harness.runner).__name__, harness.runner.caps.as_dict())
    out = run_batch(cfg, harness, items)
    summary = env_summary(batch_records(cfg))
    print(json.dumps(summary, indent=1))
    print(out)
    return 0 if out["failed"] == 0 and out["remaining"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
