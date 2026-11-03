"""Ledger maths, totals and the open-rental flag."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.conftest import Fake
from vastgpu.core.store import Store, summarize
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.records import WRITER, DownRecord, InstanceState, UpRecord

T0 = datetime(2026, 11, 3, 10, 0, tzinfo=UTC)


def state(instance_id: int, dph: float, start: datetime) -> InstanceState:
    return InstanceState(
        project="p2",
        stage="kernels",
        label="p2-kernels",
        project_dir="/tmp/p2",
        instance_id=instance_id,
        offer_id=instance_id + 1,
        started_at=start,
        max_dph=5.0,
        max_hours=3.0,
        dph=dph,
    )


def up(s: InstanceState) -> UpRecord:
    assert s.dph is not None
    return UpRecord(
        label=s.label,
        project=s.project,
        stage=s.stage,
        project_dir=s.project_dir,
        instance_id=s.instance_id,
        offer_id=s.offer_id,
        dph=s.dph,
        started_at=s.started_at,
        max_hours=s.max_hours,
        max_dph=s.max_dph,
    )


def records() -> list[UpRecord | DownRecord]:
    a = state(1, 2.4, T0)
    b = state(2, 0.5, T0 + timedelta(hours=2))
    c = state(3, 1.0, T0 + timedelta(hours=5))
    return [
        up(a),
        DownRecord.close(a, 2.4, T0 + timedelta(minutes=90), "down"),
        up(b),
        DownRecord.close(b, 0.5, T0 + timedelta(hours=6), "down"),
        up(c),  # never closed
    ]


@pytest.mark.unit
def test_down_record_maths() -> None:
    rec = DownRecord.close(state(1, 2.4, T0), 2.4, T0 + timedelta(minutes=90), "down")
    assert rec.hours == pytest.approx(1.5)
    assert rec.cost == pytest.approx(3.6)


@pytest.mark.unit
def test_summary_totals_and_open_flag() -> None:
    summary = summarize(records(), now=T0 + timedelta(hours=7))
    assert [r.open for r in summary.rentals] == [False, False, True]
    assert summary.closed_hours == pytest.approx(1.5 + 4.0)
    assert summary.closed_cost == pytest.approx(3.6 + 2.0)
    assert summary.open_count == 1
    assert summary.rentals[2].hours == pytest.approx(2.0)
    assert summary.open_cost_so_far == pytest.approx(2.0)


@pytest.mark.integration
def test_ledger_is_append_only(fake: Fake) -> None:
    store = Store(fake.home)
    recs = records()
    store.append(recs[0])
    first = (fake.home / "ledger.jsonl").read_text()
    store.append(recs[1])
    assert (fake.home / "ledger.jsonl").read_text().startswith(first)
    assert store.records() == [r.model_copy(update={"vastgpu": WRITER}) for r in recs[:2]]


@pytest.mark.integration
def test_ledger_command_text_and_json(fake: Fake) -> None:
    store = Store(fake.home)
    for rec in records():
        store.append(rec)

    result = fake.invoke("ledger")
    assert result.exit_code == 0
    assert "total: 2 closed rental(s), 5.500 h, $5.60" in result.output
    assert "!!! OPEN RENTAL: p2-kernels instance 3" in result.output
    assert "down --stage kernels" in result.output

    data = json.loads(fake.invoke("ledger", "--json").stdout)
    assert data["closed_cost"] == pytest.approx(5.6)
    assert data["open_count"] == 1
    assert [r["open"] for r in data["rentals"]] == [False, False, True]


@pytest.mark.integration
def test_empty_ledger(fake: Fake) -> None:
    result = fake.invoke("ledger")
    assert result.exit_code == 0
    assert "total: 0 closed rental(s)" in result.output
    assert "OPEN" not in result.output


@pytest.mark.integration
def test_corrupt_ledger_is_an_error(fake: Fake) -> None:
    fake.home.mkdir(parents=True)
    (fake.home / "ledger.jsonl").write_text('{"kind": "up", "label": "x"}\n')
    result = fake.invoke("ledger")
    assert result.exit_code == 1
    assert "line 1 is corrupt" in result.output


MIXED = [
    # Written by 0.7.0: no version, no pair.
    {"kind": "up", "label": "p1-bench", "project": "p1", "stage": "bench", "project_dir": "/p1",
     "instance_id": 11, "offer_id": 1, "dph": 0.39, "started_at": "2026-11-03T10:00:00Z",
     "max_hours": 3.0, "max_dph": 0.45, "image": "img:1", "gpu_name": "RTX 4090",
     "num_gpus": 1, "vm": False},
    {"kind": "down", "label": "p1-bench", "instance_id": 11, "dph": 0.39,
     "started_at": "2026-11-03T10:00:00Z", "ended_at": "2026-11-03T10:30:00Z", "hours": 0.5,
     "cost": 0.195, "reason": "run-all (exit 0)"},
    # Written by 0.8.0: `pair`, which 0.7.0 refused (extra_forbidden), and no version.
    {"kind": "up", "label": "e-runner", "project": "e", "stage": "runner", "project_dir": "/e",
     "instance_id": 12, "offer_id": 2, "dph": 0.7, "started_at": "2026-11-03T11:00:00Z",
     "max_hours": 4.0, "max_dph": 0.75, "vm": True, "pair": "e-pair"},
    {"kind": "down", "label": "e-runner", "instance_id": 12, "dph": 0.7,
     "started_at": "2026-11-03T11:00:00Z", "ended_at": "2026-11-03T12:00:00Z", "hours": 1.0,
     "cost": 0.7, "reason": "run-all (exit 1)"},
    # From a newer vastgpu: a field and a record kind this version does not know.
    {"kind": "up", "vastgpu": "0.12.0", "zone": "eu-1", "label": "p3-asr", "project": "p3",
     "stage": "asr", "project_dir": "/p3", "instance_id": 13, "offer_id": 3, "dph": 1.0,
     "started_at": "2026-11-03T12:00:00Z", "max_hours": 1.0, "max_dph": 1.1},
    {"kind": "refund", "vastgpu": "0.12.0", "instance_id": 13, "amount": 0.5},
    # A billed cost, read after down.
    {"kind": "cost", "vastgpu": "0.10.0", "label": "p1-bench", "instance_id": 11,
     "fetched_at": "2026-11-03T10:31:00Z",
     "billed": {"gpu_usd": 0.142, "storage_usd": 0.021, "download_usd": 0.6, "upload_usd": 0.008,
                "download_gb": 15.4, "upload_gb": 0.2, "lines": 4}},
]  # fmt: skip


@pytest.mark.integration
def test_a_ledger_written_by_several_versions_reads_and_sums(fake: Fake) -> None:
    """0.7.0 crashed on 0.8.0's `pair` field; every version from 0.10.0 on keeps what it does
    not know, and leaves record kinds it does not know out of the sums."""
    fake.home.mkdir(parents=True, exist_ok=True)
    (fake.home / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in MIXED))
    records = Store(fake.home).records()
    assert [r.kind for r in records] == ["up", "down", "up", "down", "up", "refund", "cost"]
    assert records[4].model_dump()["zone"] == "eu-1"  # kept, and written back if rewritten
    assert isinstance(records[0], UpRecord)
    assert records[0].vastgpu is None  # lines from before 0.10.0 carry no version
    summary = summarize(records, T0 + timedelta(hours=4))
    by_id = {r.instance_id: r for r in summary.rentals}
    assert set(by_id) == {11, 12, 13}
    assert by_id[11].billed is not None
    assert by_id[11].billed.total_usd == pytest.approx(0.771)
    assert (by_id[12].pair, by_id[12].billed, by_id[13].open) == ("e-pair", None, True)
    assert summary.billed_count == 1
    assert summary.billed_total == pytest.approx(0.771)
    shown = fake.invoke("ledger")
    assert shown.exit_code == 0, shown.output
    assert "billed (bandwidth and storage included): 1 of 2 closed rental(s)" in shown.output


@pytest.mark.unit
def test_new_lines_carry_the_writer_version_and_corrupt_lines_still_fail(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.append(up(state(1, 2.4, T0)))
    line = json.loads(store.ledger_path.read_text())
    assert line["vastgpu"] == WRITER
    with store.ledger_path.open("a") as f:
        f.write("{not json\n")
    with pytest.raises(VastgpuError, match="line 2 is corrupt"):
        store.records()
    store.ledger_path.write_text(json.dumps({"kind": "up", "label": "x"}) + "\n")
    with pytest.raises(VastgpuError, match="line 1 is corrupt"):  # a field every version writes
        store.records()


@pytest.mark.unit
def test_a_state_file_keeps_fields_this_version_does_not_know(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.ensure()
    data = state(1, 2.4, T0).model_dump(mode="json") | {"future": {"x": 1}}
    store.state_path("p2-kernels").write_text(json.dumps(data))
    read = store.read_state("p2-kernels")
    assert read is not None
    store.write_state(read.model_copy(update={"git_commit": "abc"}))
    written = json.loads(store.state_path("p2-kernels").read_text())
    assert (written["future"], written["git_commit"]) == ({"x": 1}, "abc")
