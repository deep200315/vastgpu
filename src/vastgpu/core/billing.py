"""What a rental really cost: vast.ai's invoice lines for the instance.

The ledger's own cost is dph x hours, and dph covers only the GPU and the disk while the
instance exists. Bandwidth is billed per GB on top: P1's RTX 4090 run (2026-11-03) cost $0.142
in GPU time and $0.608 in bandwidth, against a ledger cost of $0.19. So after `down`, run-all
reads the instance's invoice lines and records them (a CostRecord); `vastgpu ledger
--reconcile` reads them again later, as they can lag.
"""

import re
from collections.abc import Sequence
from datetime import UTC, timedelta

from vastgpu.core import vastai
from vastgpu.core.clock import Clock
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastaiError
from vastgpu.schemas.records import BilledCost, CostRecord, DownRecord
from vastgpu.schemas.vast import InvoiceLine

# Each kind's word in the line's description ("Instance 58977108 GPU  charge: hours * $/hr").
_KINDS = (
    ("gpu", re.compile(r"\bGPU\b")),
    ("storage", re.compile(r"\bstorage\b", re.I)),
    ("download", re.compile(r"\bdownload\b", re.I)),
    ("upload", re.compile(r"\bupload\b", re.I)),
)


def kind_of(line: InvoiceLine) -> str:
    for kind, pattern in _KINDS:
        if pattern.search(line.description):
            return kind
    return "other"


def billed_cost(lines: Sequence[InvoiceLine], instance_id: int) -> BilledCost | None:
    """The instance's charge lines summed by kind; None when there are none (yet)."""
    mine = [x for x in lines if x.instance_id == instance_id and x.type == "charge"]
    if not mine:
        return None
    usd = dict.fromkeys(("gpu", "storage", "download", "upload", "other"), 0.0)
    gb = {"download": 0.0, "upload": 0.0}
    other = []
    for line in mine:
        kind = kind_of(line)
        usd[kind] += line.amount
        if kind in gb:
            gb[kind] += line.quantity
        if kind == "other":
            other.append(line.description)
    return BilledCost(
        gpu_usd=usd["gpu"],
        storage_usd=usd["storage"],
        download_usd=usd["download"],
        upload_usd=usd["upload"],
        other_usd=usd["other"],
        download_gb=gb["download"],
        upload_gb=gb["upload"],
        lines=len(mine),
        other=other,
    )


def fetch_billed(
    downs: Sequence[DownRecord], *, clock: Clock, tries: int, wait_s: float
) -> tuple[dict[int, BilledCost], str | None]:
    """Each closed rental's billed cost, reading the invoices up to `tries` times until every
    one is there. Returns what was found and, if the last read failed, why."""
    since = min(d.started_at for d in downs).astimezone(UTC).date()
    found: dict[int, BilledCost] = {}
    problem = None
    for attempt in range(1, tries + 1):
        try:
            lines = vastai.show_charges(since)
            problem = None
        except VastaiError as e:
            lines, problem = [], str(e)
        found = {d.instance_id: c for d in downs if (c := billed_cost(lines, d.instance_id))}
        if len(found) == len(downs) or attempt == tries:
            break
        clock.sleep(wait_s)
    return found, problem


def record_billed(
    store: Store, downs: Sequence[DownRecord], billed: dict[int, BilledCost], clock: Clock
) -> None:
    for d in downs:
        if d.instance_id in billed:
            store.append(
                CostRecord(
                    label=d.label,
                    instance_id=d.instance_id,
                    fetched_at=clock.now(),
                    billed=billed[d.instance_id],
                )
            )


def describe(billed: BilledCost, estimate: float | None = None) -> str:
    text = (
        f"billed: GPU ${billed.gpu_usd:.3f} + storage ${billed.storage_usd:.3f} + bandwidth "
        f"${billed.bandwidth_usd:.3f} ({billed.download_gb:.2f} GB down, "
        f"{billed.upload_gb:.2f} GB up)"
    )
    if billed.other_usd:
        text += f" + other ${billed.other_usd:.3f}"
    text += f" = ${billed.total_usd:.2f}"
    if estimate is not None:
        text += f"; the dph estimate was ${estimate:.2f}"
    return text


def reconcile(
    store: Store, clock: Clock, days: float
) -> tuple[list[tuple[DownRecord, BilledCost | None, bool]], str | None]:
    """Read the invoices once for every rental closed in the last `days` days and record each
    billed cost that is new or changed. Returns (rental, billed or None, recorded) rows and the
    read's error, if it failed."""
    records = store.records()
    latest = {r.instance_id: r.billed for r in records if isinstance(r, CostRecord)}
    since = clock.now() - timedelta(days=days)
    downs = [r for r in records if isinstance(r, DownRecord) and r.ended_at >= since]
    if not downs:
        return [], None
    billed, problem = fetch_billed(downs, clock=clock, tries=1, wait_s=0)
    changed = [
        d
        for d in downs
        if d.instance_id in billed and billed[d.instance_id] != latest.get(d.instance_id)
    ]
    record_billed(store, changed, billed, clock)
    return [(d, billed.get(d.instance_id), d in changed) for d in downs], problem
