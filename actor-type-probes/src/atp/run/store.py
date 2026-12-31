"""Run storage on Drive. A run is done only when its validated JSON line is on Drive."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from atp.io import append_jsonl, read_jsonl
from atp.schemas import RunRecord


class RunStore:
    def __init__(self, drive_root: str | Path):
        self.root = Path(drive_root)
        self.runs_dir = self.root / "runs"

    def runs_file(self, batch: str) -> Path:
        return self.runs_dir / f"{batch}.jsonl"

    def append(self, record: RunRecord | dict, batch: str) -> None:
        rec = record if isinstance(record, RunRecord) else RunRecord.model_validate(record)
        append_jsonl(self.runs_file(batch), rec.model_dump(mode="json"))

    def iter_records(self, batch: str | None = None) -> Iterator[dict]:
        files = [self.runs_file(batch)] if batch else sorted(self.runs_dir.glob("*.jsonl"))
        for f in files:
            yield from read_jsonl(f)

    def done_ids(self, batch: str) -> set[str]:
        """Runs finished in this batch only. Run ids don't name the model, so another batch's
        runs (such as the M2 4B runs) must never count as done for this one."""
        return {r["run_id"] for r in self.iter_records(batch) if "run_id" in r}
