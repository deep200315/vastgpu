"""vastgpu's home: the append-only ledger, per-label state files, logs."""

import fcntl
import json
import os
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.project import CPU_SHAPE
from vastgpu.schemas.records import (
    WRITER,
    CostRecord,
    DownRecord,
    InstanceState,
    KaggleRecord,
    KaggleRunState,
    LedgerRecord,
    LedgerSummary,
    Rental,
    UpRecord,
    Versioned,
    parse_record,
)

Record = LedgerRecord


class Store:
    def __init__(self, home: Path) -> None:
        self.home = home.expanduser()
        self.ledger_path = self.home / "ledger.jsonl"
        self.instances_dir = self.home / "instances"
        self.logs_dir = self.home / "logs"
        self.tmp_dir = self.home / "tmp"
        self.known_hosts_dir = self.home / "known_hosts"
        self.kaggle_dir = self.home / "kaggle"
        # The owner's destroy-only key for VM watchdogs (watchdog.read_key); never written here.
        self.watchdog_key_path = self.home / "watchdog_api_key"

    def ensure(self) -> None:
        dirs = (self.instances_dir, self.logs_dir, self.tmp_dir, self.known_hosts_dir)
        for d in (*dirs, self.kaggle_dir):
            d.mkdir(parents=True, exist_ok=True)

    # state files -------------------------------------------------------------

    def state_path(self, label: str) -> Path:
        return self.instances_dir / f"{label}.json"

    def read_state(self, label: str) -> InstanceState | None:
        path = self.state_path(label)
        if not path.exists():
            return None
        try:
            return InstanceState.model_validate_json(path.read_text())
        except ValidationError as e:
            raise VastgpuError(f"{path} is corrupt; fix or remove it by hand:\n{e}") from None

    def write_state(self, state: InstanceState) -> None:
        self.ensure()
        path = self.state_path(state.label)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2) + "\n")
        os.replace(tmp, path)

    def lock_path(self, label: str) -> Path:
        """Held (flock) by the vastgpu driving the label's rental: run-all or resume."""
        return self.instances_dir / f"{label}.lock"

    def driven(self, label: str) -> bool:
        """A vastgpu holds the label's lock now (the lock ends with its process)."""
        path = self.lock_path(label)
        if not path.exists():
            return False
        with path.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def clear_state(self, label: str) -> None:
        self.state_path(label).unlink(missing_ok=True)

    def states(self) -> tuple[list[InstanceState], list[str]]:
        """Every state file, of any project: those that read, and why each other did not."""
        found, problems = [], []
        if not self.instances_dir.is_dir():
            return [], []
        for path in sorted(self.instances_dir.glob("*.json")):
            try:
                state = self.read_state(path.stem)
            except VastgpuError as e:
                problems.append(str(e))
                continue
            if state is not None:
                found.append(state)
        return found, problems

    # Kaggle run state ----------------------------------------------------------

    def kaggle_path(self, label: str) -> Path:
        return self.kaggle_dir / f"{label}.json"

    def read_kaggle(self, label: str) -> KaggleRunState | None:
        path = self.kaggle_path(label)
        if not path.exists():
            return None
        try:
            return KaggleRunState.model_validate_json(path.read_text())
        except ValidationError as e:
            raise VastgpuError(f"{path} is corrupt; fix or remove it by hand:\n{e}") from None

    def write_kaggle(self, state: KaggleRunState) -> None:
        self.ensure()
        path = self.kaggle_path(state.label)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2) + "\n")
        os.replace(tmp, path)

    def clear_kaggle(self, label: str) -> None:
        self.kaggle_path(label).unlink(missing_ok=True)

    # ledger ------------------------------------------------------------------

    def append(self, record: Record) -> None:
        self.ensure()
        if isinstance(record, Versioned):
            record = record.model_copy(update={"vastgpu": WRITER})
        with self.ledger_path.open("a") as f:
            f.write(record.model_dump_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def records(self) -> list[Record]:
        if not self.ledger_path.exists():
            return []
        out = []
        for n, line in enumerate(self.ledger_path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                out.append(parse_record(data))
            except (ValueError, ValidationError) as e:
                # Unknown fields and kinds are fine (another vastgpu version wrote them); a line
                # that is not a record at all, or lacks a field every version writes, is not.
                raise VastgpuError(f"{self.ledger_path} line {n} is corrupt:\n{e}") from None
        return out


def summarize(
    records: Sequence[Record], now: datetime, kaggle_weekly_quota_hours: float = 30.0
) -> LedgerSummary:
    downs = {r.instance_id: r for r in records if isinstance(r, DownRecord)}
    billed = {r.instance_id: r.billed for r in records if isinstance(r, CostRecord)}  # last wins
    rentals = []
    for up in (r for r in records if isinstance(r, UpRecord)):
        down = downs.get(up.instance_id)
        if down is not None:
            ended, hours, cost = down.ended_at, down.hours, down.cost
        else:
            ended, hours = None, max(0.0, (now - up.started_at).total_seconds() / 3600)
            cost = up.dph * hours
        rentals.append(
            Rental(
                label=up.label,
                project_dir=up.project_dir,
                stage=up.stage,
                instance_id=up.instance_id,
                offer_id=up.offer_id,
                dph=up.dph,
                started_at=up.started_at,
                ended_at=ended,
                hours=hours,
                cost=cost,
                open=down is None,
                pair=up.pair,
                billed=billed.get(up.instance_id),
            )
        )
    closed = [r for r in rentals if not r.open]
    still_open = [r for r in rentals if r.open]
    kaggle = [r for r in records if isinstance(r, KaggleRecord)]
    week_ago = now - timedelta(days=7)
    return LedgerSummary(
        rentals=rentals,
        closed_hours=sum(r.hours for r in closed),
        closed_cost=sum(r.cost for r in closed),
        open_count=len(still_open),
        open_cost_so_far=sum(r.cost for r in still_open),
        kaggle_runs=kaggle,
        kaggle_hours_last_7_days=sum(
            r.hours for r in kaggle if r.ended_at >= week_ago and r.machine_shape != CPU_SHAPE
        ),
        kaggle_weekly_quota_hours=kaggle_weekly_quota_hours,
        billed_count=sum(r.billed is not None for r in closed),
        billed_total=sum(r.billed.total_usd for r in closed if r.billed is not None),
    )
