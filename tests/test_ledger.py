"""Ledger maths, totals and the open-rental flag."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from tests.conftest import Fake
from vastgpu.core.store import Store, summarize
from vastgpu.schemas.records import DownRecord, InstanceState, UpRecord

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
    assert store.records() == recs[:2]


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
