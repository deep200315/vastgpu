"""`vastgpu sweep`: destroy every recorded rental whose deadline has passed.

A Mac watchdog (`watchdog = "mac"`) is a process on this Mac, so it dies when the Mac restarts
(the owner's Mac restarted at about 04:25 UTC on 2026-11-04), and the VM it watched would bill
until someone noticed. The sweep is the backstop. It reads every state file in
$VASTGPU_HOME/instances/, of any project. For each rental past its deadline, it:

1. destroys the instance unless vast.ai says it is already gone, and waits until vast.ai
   confirms it gone;
2. stops its Mac watchdog if one still runs (it would have destroyed it too);
3. writes the ledger's `down` record and clears the state file, unless the watchdog got there
   first;
4. records what vast.ai billed (`cost`) once its invoices have it, or says to run `vastgpu
   ledger --reconcile` later.

Every step goes to the console and to $VASTGPU_HOME/logs/sweep.log. No key is read: the
`vastai` CLI uses the owner's login itself.

The deadline is the state's `deadline_utc`: create + max_hours for a Mac watchdog, or the
inside watchdog's own, read once it armed. An inside watchdog whose deadline was never read
counts from create + max_hours + the boot and arm timeouts, the latest it could have armed, so
the sweep never cuts a rental shorter than its own watchdog would.

An error (no network, vast.ai down) is retried twice, 10 s and then 20 s later. An instance
still not confirmed gone stays recorded for the next sweep, and the sweep exits 1. Running it
again is safe: a closed rental has no state file. A lock in $VASTGPU_HOME keeps two sweeps
from closing one rental twice. `up` and `run-all` sweep first; the opt-in sweep agent
(sweep_agent.py) sweeps at login and every 5 minutes.
"""

import contextlib
import fcntl
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal, Protocol

from vastgpu.config import Settings
from vastgpu.core import billing, mac_watchdog
from vastgpu.core.clock import Clock
from vastgpu.core.mac_watchdog import Watcher, utc
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.records import BilledCost, DownRecord, InstanceState

TRIES = 3
RETRY_S = 10.0  # before the second try; doubled before the third
LOG_NAME = "sweep.log"

Result = Literal["destroyed", "already gone", "closed by its watchdog", "failed"]


class Client(mac_watchdog.Client, Protocol):
    def billed(
        self, downs: Sequence[DownRecord], clock: Clock
    ) -> tuple[dict[int, BilledCost], str | None]: ...


class VastaiClient(mac_watchdog.VastaiClient):
    """The owner's own vastai login. One invoice read, no waiting: a sweep must be quick, and
    `ledger --reconcile` reads the rest later."""

    def billed(
        self, downs: Sequence[DownRecord], clock: Clock
    ) -> tuple[dict[int, BilledCost], str | None]:
        return billing.fetch_billed(downs, clock=clock, tries=1, wait_s=0)


@dataclass(frozen=True)
class Swept:
    label: str
    instance_id: int
    deadline: datetime
    result: Result
    record: DownRecord | None = None
    error: str | None = None


@dataclass
class Report:
    swept: list[Swept] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)  # state files that did not read
    pending: list[tuple[InstanceState, datetime]] = field(default_factory=list)  # not yet due

    @property
    def ok(self) -> bool:
        return not self.unreadable and all(s.result != "failed" for s in self.swept)


def deadline_of(state: InstanceState, settings: Settings) -> datetime:
    if state.deadline_utc is not None:
        return state.deadline_utc
    end = state.started_at + timedelta(hours=state.max_hours)
    if state.watchdog == "mac":
        return end
    boot, arm = (
        (settings.vm_boot_timeout_s, settings.vm_arm_timeout_s)
        if state.vm
        else (settings.boot_timeout_s, settings.arm_timeout_s)
    )
    return end + timedelta(seconds=boot + arm)


def _gone_now(client: Client, instance_id: int) -> bool:
    inst = client.show(instance_id)
    return inst is None or inst.cur_state == "unloaded"


def _destroy(
    client: Client, instance_id: int, clock: Clock, settings: Settings
) -> tuple[bool, float | None]:
    """Destroy unless already gone, then wait until vast.ai confirms it gone. Whether it was
    still there, and its $/h as last seen. Raises on any error."""
    inst = client.show(instance_id)
    if inst is None or inst.cur_state == "unloaded":
        return False, None
    client.destroy(instance_id)
    until = clock.monotonic() + settings.destroy_timeout_s
    while not _gone_now(client, instance_id):
        if clock.monotonic() > until:
            raise VastgpuError(
                f"instance {instance_id} still shows after destroy and "
                f"{settings.destroy_timeout_s:.0f} s"
            )
        clock.sleep(settings.poll_seconds)
    return True, inst.dph


def _sweep_one(
    store: Store,
    state: InstanceState,
    deadline: datetime,
    settings: Settings,
    clock: Clock,
    client: Client,
    watcher: Watcher,
    log: Callable[[str], None],
) -> Swept:
    who = "Mac watchdog" if state.watchdog == "mac" else "watchdog inside"
    name = f"{state.label} instance {state.instance_id}"
    log(f"{name}: past its deadline {utc(deadline)} ({who})")
    for attempt in range(1, TRIES + 1):
        try:
            alive, dph = _destroy(client, state.instance_id, clock, settings)
            break
        except Exception as e:  # anything: try again, then leave it for the next sweep
            if attempt == TRIES:
                log(f"{name}: NOT CONFIRMED GONE after {TRIES} tries ({e}); still recorded")
                return Swept(state.label, state.instance_id, deadline, "failed", error=str(e))
            wait = RETRY_S * 2 ** (attempt - 1)
            log(f"{name}: error: {e}; trying again in {wait:g} s")
            clock.sleep(wait)
    log(f"{name}: destroyed" if alive else f"{name}: already gone")
    if state.watchdog_pid is not None and watcher.stop(state):
        log(f"{name}: stopped its Mac watchdog (pid {state.watchdog_pid})")
    current = store.read_state(state.label)
    if current is None or current.instance_id != state.instance_id:
        downs = [
            r
            for r in store.records()
            if isinstance(r, DownRecord) and r.instance_id == state.instance_id
        ]
        log(f"{name}: its watchdog closed it in the ledger")
        return Swept(
            state.label,
            state.instance_id,
            deadline,
            "closed by its watchdog",
            downs[-1] if downs else None,
        )
    reason = f"sweep: past its deadline {utc(deadline)} ({who})" + (
        "" if alive else ", already gone"
    )
    record = mac_watchdog.close_ledger(
        store, state.label, state.instance_id, dph, clock, reason, lambda m: log(f"{name}: {m}")
    )
    return Swept(
        state.label,
        state.instance_id,
        deadline,
        "destroyed" if alive else "already gone",
        record,
    )


@contextlib.contextmanager
def _locked(store: Store) -> Iterator[None]:
    """One sweep at a time (the agent's and an `up`'s may meet)."""
    store.ensure()
    with (store.home / "sweep.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _logger(store: Store, clock: Clock, out: Callable[[str], None]) -> Callable[[str], None]:
    def log(msg: str) -> None:
        out(f"sweep: {msg}")
        with (store.logs_dir / LOG_NAME).open("a") as f:
            f.write(f"{utc(clock.now())} {msg}\n")

    return log


def sweep(
    store: Store,
    settings: Settings,
    clock: Clock,
    client: Client,
    watcher: Watcher,
    out: Callable[[str], None] = print,
    *,
    quiet: bool = False,
) -> Report:
    """Destroy and close every recorded rental past its deadline. quiet: say nothing when
    nothing was due (the agent's 5-minute runs, and `up`)."""
    report = Report()
    with _locked(store):
        log = _logger(store, clock, out)
        states, report.unreadable = store.states()
        for problem in report.unreadable:
            log(f"cannot read a state file: {problem}")
        now = clock.now()
        for state in states:
            deadline = deadline_of(state, settings)
            if now < deadline:
                report.pending.append((state, deadline))
                continue
            report.swept.append(
                _sweep_one(store, state, deadline, settings, clock, client, watcher, log)
            )
        _record_costs(store, clock, client, report, log)
    for state, deadline in report.pending:
        if state.watchdog == "mac" and not watcher.running(state) and not quiet:
            out(
                f"sweep: warning: {state.label} instance {state.instance_id} has no running "
                f"Mac watchdog (pid {state.watchdog_pid}; did this Mac restart?). The first "
                f"sweep after {utc(deadline)} destroys it; `vastgpu down` ends it now."
            )
    if not report.swept and not report.unreadable and not quiet:
        upcoming = min((d for _, d in report.pending), default=None)
        out(
            f"sweep: nothing past its deadline ({len(report.pending)} rental(s) recorded"
            + (f", the next deadline {utc(upcoming)})" if upcoming else ")")
        )
    return report


def _record_costs(
    store: Store, clock: Clock, client: Client, report: Report, log: Callable[[str], None]
) -> None:
    downs = [s.record for s in report.swept if s.record is not None and s.result != "failed"]
    if not downs:
        return
    billed, problem = client.billed(downs, clock)
    billing.record_billed(store, downs, billed, clock)
    for d in downs:
        if d.instance_id in billed:
            log(f"{d.label} instance {d.instance_id}: {billing.describe(billed[d.instance_id])}")
        else:
            why = f" ({problem})" if problem else ""
            log(
                f"{d.label} instance {d.instance_id}: not in vast.ai's invoices yet{why}; "
                f"`vastgpu ledger --reconcile` reads it later"
            )
