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
from closing one rental twice. `up`, `run-all` and `resume` sweep first; the opt-in sweep agent
(sweep_agent.py) sweeps at login and every 5 minutes.

It never resumes a rental. It names each one still within its deadline that no vastgpu drives
(its run-all or resume died with the Mac), with the `resume` and `down` commands for it; the
agent does so once per boot of this Mac.
"""

import contextlib
import fcntl
import json
import re
import shlex
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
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
    """The recorded deadline, or for an inside watchdog that never reported one, create +
    max_hours + the boot and arm timeouts the rental used (recorded since 0.12.0; this
    vastgpu's settings for an older state file)."""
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
    boot = state.boot_timeout_s if state.boot_timeout_s is not None else boot
    arm = state.arm_timeout_s if state.arm_timeout_s is not None else arm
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
    report_live: bool = True,
    boot: Callable[[], str | None] = lambda: boot_id(),
) -> Report:
    """Destroy and close every recorded rental past its deadline, then name each rental still
    within it that no vastgpu drives (report_live), one line each: a run-all or resume died
    with the Mac. It never resumes them. quiet (the agent): say nothing when nothing was due,
    and name a live rental once per boot of this Mac."""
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
        if report_live:
            _report_live(store, report, watcher, log, boot() if quiet else None, quiet)
    if not report.swept and not report.unreadable and not quiet:
        upcoming = min((d for _, d in report.pending), default=None)
        out(
            f"sweep: nothing past its deadline ({len(report.pending)} rental(s) recorded"
            + (f", the next deadline {utc(upcoming)})" if upcoming else ")")
        )
    return report


def boot_id() -> str | None:
    """When this machine last booted (macOS `sysctl kern.boottime`, Linux /proc/stat), so the
    agent names a live rental once per boot; None when neither answers."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, timeout=10
        ).stdout
        if match := re.search(r"sec = (\d+)", out):
            return match.group(1)
    except (OSError, subprocess.TimeoutExpired):
        pass
    with contextlib.suppress(OSError):
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime "):
                return line.split()[1]
    return None


REPORTED = "sweep-reported.json"


def _report_live(
    store: Store,
    report: Report,
    watcher: Watcher,
    log: Callable[[str], None],
    boot: str | None,
    once_per_boot: bool,
) -> None:
    path = store.home / REPORTED
    seen: list[str] = []
    if once_per_boot and boot is not None:
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(path.read_text())
            if data.get("boot") == boot:
                seen = list(data.get("seen", []))
    for state, deadline in report.pending:
        key = f"{state.label}:{state.instance_id}"
        if store.driven(state.label) or key in seen:
            continue
        seen.append(key)
        stage = state.pair.removeprefix(f"{state.project}-") if state.pair else state.stage
        project = shlex.quote(state.project_dir)
        unwatched = state.watchdog == "mac" and not watcher.running(state)
        log(
            f"{state.label} instance {state.instance_id}: within its deadline {utc(deadline)}"
            f" (phase {state.phase or 'unknown'}), and no vastgpu is driving it"
            + ("; its Mac watchdog is not running" if unwatched else "")
            + f". `vastgpu --project {project} resume --stage {stage}` carries it on; "
            f"`vastgpu --project {project} down --stage {stage}` ends it."
        )
    if once_per_boot and boot is not None:
        path.write_text(json.dumps({"boot": boot, "seen": seen}) + "\n")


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
