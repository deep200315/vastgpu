"""What a rental really cost: invoice lines read after down and by `ledger --reconcile`, and
bandwidth priced into offers, estimates, --cheapest and the pair's cost cap.

vast.ai bills bandwidth per GB on top of dph: P1's RTX 4090 run (2026-11-03) was billed $0.142
of GPU time and $0.608 of bandwidth against a ledger cost of $0.19."""

import json
import tomllib
from datetime import UTC, date, datetime

import pytest

from tests.conftest import FIXTURES, INSTANCE_ID, PROJECT_TOML, Fake
from vastgpu.core import billing, rental
from vastgpu.core.project import bandwidth_usd, estimate_usd, offer_problems, stage_query
from vastgpu.core.vastai import Output, parse_offers
from vastgpu.schemas.project import ProjectConfig
from vastgpu.schemas.vast import InvoiceLine, Offer

RUN_ALL = ("run-all", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5", "--yes")


def lines() -> list[InvoiceLine]:
    return [
        InvoiceLine.model_validate(x)
        for x in json.loads((FIXTURES / "synthetic_invoices.json").read_text())
    ]


def stage(**changes: object):  # type: ignore[no-untyped-def]
    data = tomllib.loads(PROJECT_TOML)
    data["stage"][0].update(changes)
    return ProjectConfig.model_validate(data).vast_stage("kernels")


def offers() -> list[Offer]:
    return parse_offers(Output((FIXTURES / "synthetic_offers_dph_total.json").read_text(), ""))


@pytest.mark.unit
@pytest.mark.contract
def test_invoice_lines_sum_by_kind_for_one_instance() -> None:
    billed = billing.billed_cost(lines(), INSTANCE_ID)
    assert billed is not None
    assert (billed.gpu_usd, billed.storage_usd, billed.download_usd, billed.upload_usd) == (
        3.0,
        0.151,
        0.4,
        0.01,
    )
    assert (billed.download_gb, billed.upload_gb, billed.lines, billed.other) == (20.0, 0.5, 4, [])
    assert billed.bandwidth_usd == pytest.approx(0.41)
    assert billed.total_usd == pytest.approx(3.561)
    assert billing.billed_cost(lines(), 999) is None  # nothing billed yet
    assert billing.describe(billed, 0.79) == (
        "billed: GPU $3.000 + storage $0.151 + bandwidth $0.410 (20.00 GB down, 0.50 GB up) "
        "= $3.56; the dph estimate was $0.79"
    )


@pytest.mark.unit
def test_an_unknown_line_is_kept_as_other_and_payments_are_not_charges() -> None:
    odd = InvoiceLine(
        instance_id=5, type="charge", description="Instance 5 static IP charge", quantity=1,
        amount=0.25, timestamp=0,
    )  # fmt: skip
    paid = odd.model_copy(update={"type": "payment", "amount": -9.0})
    billed = billing.billed_cost([odd, paid], 5)
    assert billed is not None
    assert (billed.other_usd, billed.other, billed.total_usd) == (
        0.25,
        ["Instance 5 static IP charge"],
        0.25,
    )
    assert "+ other $0.250" in billing.describe(billed)


@pytest.mark.integration
def test_run_all_reads_the_bill_after_down(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL)
    assert result.exit_code == 0, result.output
    (call,) = fake.calls_named("show", "invoices")
    assert call == ["show", "invoices", "--only_charges", "--start_date", "2026-11-03", "--raw"]
    *_, cost = fake.ledger_lines()
    assert (cost["kind"], cost["instance_id"], cost["billed"]["download_gb"]) == (
        "cost",
        INSTANCE_ID,
        20.0,
    )
    ledger = fake.invoke("ledger")
    assert "billed (bandwidth and storage included): 1 of 1 closed rental(s)" in ledger.output
    assert "    3.56    0.41" in ledger.output  # billed and bandwidth columns


@pytest.mark.integration
def test_a_lagging_bill_is_read_later_by_reconcile(fake: Fake) -> None:
    fake.scenario(invoices=["synthetic_invoices_empty.json"] * 2 + ["synthetic_invoices.json"])
    result = fake.invoke(*RUN_ALL)
    assert result.exit_code == 0, result.output  # a missing bill fails nothing
    assert len(fake.calls_named("show", "invoices")) == 2  # VASTGPU_INVOICE_TRIES
    assert 30 in fake.clock.sleeps  # VASTGPU_INVOICE_WAIT_S between the reads
    assert "p2-kernels: not in vast.ai's invoices yet; run `vastgpu ledger --reconcile`" in (
        result.output
    )
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down"]
    first = fake.invoke("ledger", "--reconcile")
    assert first.exit_code == 0, first.output
    assert f"p2-kernels {INSTANCE_ID}: billed: GPU $3.000" in first.output
    assert "(recorded)" in first.output
    again = fake.invoke("ledger", "--reconcile")
    assert "(unchanged)" in again.output
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down", "cost"]


@pytest.mark.integration
def test_a_failed_invoice_read_is_a_warning(fake: Fake) -> None:
    fake.scenario(stderr={"show invoices": "synthetic_error_401.json"})
    result = fake.invoke(*RUN_ALL)
    assert result.exit_code == 0, result.output
    assert "not in vast.ai's invoices yet (vastai show invoices failed: HTTP 401" in result.output
    assert fake.invoke("ledger", "--reconcile").exit_code == 1


@pytest.mark.unit
def test_bandwidth_is_priced_into_each_offer() -> None:
    cheap, dear = offers()  # $2.10/h at $0.004/GB down, $2.60/h at $0.02/GB down
    heavy = stage(expected_download_gb=100.0, expected_upload_gb=10.0)
    assert bandwidth_usd(heavy, cheap) == pytest.approx(0.004 * 100 + 0.006 * 10)
    assert estimate_usd(heavy, cheap, 3.0) == pytest.approx(2.1 * 3 + 0.46)
    assert bandwidth_usd(stage(), dear) == 0.0  # nothing expected, nothing priced
    unpriced = cheap.model_copy(update={"inet_down_cost": None})
    assert bandwidth_usd(heavy, unpriced) == pytest.approx(0.06)  # the unknown part counts 0


@pytest.mark.unit
def test_cheapest_ranks_by_estimated_total_not_dph(monkeypatch: pytest.MonkeyPatch) -> None:
    cheap, dear = offers()
    greedy = cheap.model_copy(update={"id": 1003, "inet_down_cost": 0.05})  # cheap GPU, dear GB
    monkeypatch.setattr(rental, "_search", lambda s: {o.id: o for o in (cheap, dear, greedy)})
    by_dph = rental.cheapest_offers(stage(), 5.0, 3.0)
    assert [o.id for o in by_dph] == [1001, 1003, 1002]  # no traffic expected: dph decides
    heavy = rental.cheapest_offers(stage(expected_download_gb=200.0), 5.0, 3.0)
    # 1001: 6.30 + 0.80, 1002: 7.80 + 4.00, 1003: 6.30 + 10.00
    assert [o.id for o in heavy] == [1001, 1002, 1003]


@pytest.mark.unit
def test_a_stage_can_cap_bandwidth_prices() -> None:
    cheap, dear = offers()
    capped = stage(max_inet_down_cost=0.01, max_inet_up_cost=0.03)
    query = stage_query(capped, "H100_SXM").split()
    assert "inet_down_cost<=0.01" in query and "inet_up_cost<=0.03" in query
    assert offer_problems(capped, cheap, None) == []
    assert offer_problems(capped, dear, None) == [
        "download bandwidth $0.0200/GB is above the stage's $0.01/GB cap"
    ]
    unpriced = cheap.model_copy(update={"inet_down_cost": None})
    assert offer_problems(capped, unpriced, None) == [
        "download bandwidth no price is above the stage's $0.01/GB cap"
    ]
    with pytest.raises(ValueError, match="must not set 'inet_down_cost'"):
        stage(extra_query=["inet_down_cost<=0.5"])


@pytest.mark.integration
def test_offers_and_the_estimate_show_bandwidth(fake: Fake) -> None:
    fake.write_toml(
        PROJECT_TOML.replace("max_hours = 3.0", "max_hours = 3.0\nexpected_download_gb = 50")
    )
    listed = fake.invoke("offers", "--stage", "kernels")
    assert listed.exit_code == 0, listed.output
    first = listed.output.splitlines()[1].split()
    assert first[0] == "1001"
    assert first[-5:-2] == ["0.0040", "0.0060", "6.50"]  # 3 h x $2.10 + 50 GB x $0.004
    planned = fake.invoke("up", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5")
    assert "the stage expects 50 GB down and 0 GB up, about $0.20" in planned.output


@pytest.mark.unit
def test_invoice_dates_are_utc_days() -> None:
    assert datetime(2026, 11, 3, 23, 30, tzinfo=UTC).date() == date(2026, 11, 3)
