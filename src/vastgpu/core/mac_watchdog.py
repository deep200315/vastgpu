"""The Mac watchdog: a detached process on this Mac that destroys one instance at its deadline,
for a vm stage with `watchdog = "mac"`.

vast.ai gives a VM no CONTAINER_API_KEY, so a watchdog inside the VM needs a destroy-only key
from the owner, and vast.ai refused to create one (HTTP 401 "not authorized to create an API
key with these permissions", three times). This watchdog uses the owner's own vastai login
instead, through the same `vastai` CLI as every other command, so no key leaves the Mac and
vastgpu never reads one.

`ProcessWatcher.start` runs `caffeinate -i <python> -P -m vastgpu.core.mac_watchdog ...` in a
new session right after create, so it outlives run-all crashing and the terminal closing, and
the Mac does not idle-sleep while it waits. The process sleeps until the deadline (create +
max_hours) a minute at a time against the wall clock: monotonic time stands still while a Mac
sleeps, so one long sleep would overshoot a deadline the Mac slept through. Then it sends
`vastai destroy instance` until `show instance` confirms the instance is gone, waiting 10 s,
doubling to 5 min, between tries; it never gives up while the instance may be billing. It
destroys nothing when the instance is already gone. It logs to
$VASTGPU_HOME/logs/<label>-<instance>-mac-watchdog.log and closes the rental in the ledger (a
`down` record) unless vastgpu already has.

macOS caffeinate keeps the pid it was started as for the command it runs and forks itself
beside it, holding the assertion on the command's behalf until it exits (seen with `ps` and
`pmset -g assertions`, 2026-11-04). So the pid in the state file is the watcher's, and both
share its process group. `ProcessWatcher.stop` (down, the end of run-all, a failed up: after
the instance is confirmed gone) ends that group, once `ps` shows the pid is still this
instance's watcher.

The instance is protected only while this Mac is on and online. caffeinate -i stops idle
sleep, not the sleep the owner asks for (closing the lid, the Apple menu).
"""

import argparse
import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, Protocol

from vastgpu.core import vastai
from vastgpu.core.clock import Clock, SystemClock
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.records import DownRecord, InstanceState, UpRecord
from vastgpu.schemas.vast import Instance

MODULE = "vastgpu.core.mac_watchdog"
STEP_S = 60.0  # the longest sleep before the deadline; the wall clock is read after each
RETRY_S, RETRY_MAX_S = 10.0, 300.0  # between tries after the deadline: 10 s, doubling to 5 min
READY_TIMEOUT_S = 20.0  # start waits this long for the process to log that it is watching
STOP_TIMEOUT_S = 10.0  # stop waits this long after SIGTERM, then as long again after SIGKILL
WATCHING = "watching instance"

Log = Callable[[str], None]


class Stopped(BaseException):
    """SIGTERM from stop, raised wherever the watcher waits (not an Exception, so the retry
    loop does not swallow it)."""


class Client(Protocol):
    def show(self, instance_id: int) -> Instance | None: ...

    def destroy(self, instance_id: int) -> None: ...


class VastaiClient:
    """The owner's own vastai login, through vastgpu's checked wrappers."""

    def show(self, instance_id: int) -> Instance | None:
        return vastai.show_instance(instance_id)

    def destroy(self, instance_id: int) -> None:
        with contextlib.suppress(vastai.NotFound):  # 404: already gone
            vastai.destroy_instance(instance_id)


class Watcher(Protocol):
    """What rental needs: start one for a new instance (its pid), and stop it after a down;
    the sweep asks whether one still runs."""

    def start(self, store: Store, state: InstanceState, deadline: datetime) -> int: ...

    def stop(self, state: InstanceState) -> bool: ...

    def running(self, state: InstanceState) -> bool: ...


def utc(when: datetime) -> str:
    return f"{when.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"


def log_path(store: Store, label: str, instance_id: int) -> Path:
    return store.logs_dir / f"{label}-{instance_id}-mac-watchdog.log"


# the watcher process -----------------------------------------------------------


def wait_until(deadline: datetime, clock: Clock) -> None:
    """Sleep until the wall clock reaches the deadline, STEP_S at most at a time."""
    while (left := (deadline - clock.now()).total_seconds()) > 0:
        clock.sleep(min(left, STEP_S))


def _gone(inst: Instance | None) -> bool:
    return inst is None or inst.cur_state == "unloaded"


def destroy_until_gone(
    client: Client, instance_id: int, clock: Clock, log: Log
) -> tuple[float | None, bool]:
    """Destroy until show_instance says the instance is gone, retrying any error with backoff.
    Returns its last seen $/h (None if never seen) and whether this call sent a destroy."""
    wait, dph, sent = RETRY_S, None, False
    while True:
        try:
            inst = client.show(instance_id)
            if _gone(inst):
                log("the instance is gone" if sent else "the instance was already gone")
                return dph, sent
            assert inst is not None
            dph = inst.dph
            log(f"destroying instance {instance_id} (status {inst.status})")
            client.destroy(instance_id)
            sent = True
            if _gone(client.show(instance_id)):
                log("the instance is gone")
                return dph, sent
            log(f"destroy sent; checking again in {wait:g} s")
        except Exception as e:  # anything at all: the instance may still be billing
            log(f"error: {e}; trying again in {wait:g} s")
        clock.sleep(wait)
        wait = min(wait * 2, RETRY_MAX_S)


def close_ledger(
    store: Store,
    label: str,
    instance_id: int,
    dph: float | None,
    clock: Clock,
    reason: str,
    log: Log,
) -> DownRecord | None:
    """The rental's `down` record, unless vastgpu closed it already (the state file then names
    no instance, or a newer one). Written before the state file goes: a crash in between
    leaves an extra `down` for a later down to write, never an open rental."""
    state = store.read_state(label)
    if state is None or state.instance_id != instance_id:
        log("vastgpu already closed this rental in the ledger")
        return None
    if state.dph is None and dph is not None:  # run-all died before it read the price
        store.append(UpRecord.open(state, dph))
        state = state.model_copy(update={"dph": dph})
    if state.dph is None:
        store.clear_state(label)
        log("warning: its price was never read back; check the vast.ai billing page")
        return None
    record = DownRecord.close(state, state.dph, clock.now(), reason)
    store.append(record)
    store.clear_state(label)
    log(f"ledger: down after {record.hours:.3f} h, ${record.cost:.2f} at ${record.dph:.4f}/h")
    return record


def watch(
    store: Store,
    label: str,
    instance_id: int,
    deadline: datetime,
    *,
    clock: Clock,
    client: Client,
    log: Log,
    hold: Callable[[], None] = lambda: None,
) -> DownRecord | None:
    """Wait for the deadline, destroy the instance, close its ledger entry. hold() is called
    before the ledger write, which a stop must not cut in half."""
    log(f"{WATCHING} {instance_id} ({label}): destroys it at {utc(deadline)}, pid {os.getpid()}")
    wait_until(deadline, clock)
    log(f"deadline {utc(deadline)} reached")
    dph, sent = destroy_until_gone(client, instance_id, clock, log)
    hold()
    reason = f"mac watchdog: deadline {utc(deadline)}" + ("" if sent else ", already gone")
    return close_ledger(store, label, instance_id, dph, clock, reason, log)


def _printer(clock: Clock) -> Log:
    def log(msg: str) -> None:
        print(f"{utc(clock.now())} vastgpu-mac-watchdog {msg}", flush=True)

    return log


def _stopped(signum: int, frame: FrameType | None) -> None:
    raise Stopped


def _ignore_stop() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def main(argv: list[str] | None = None) -> int:
    """The detached process: `python -P -m vastgpu.core.mac_watchdog --home ... --label ...
    --instance ... --deadline <UTC ISO time>`; output goes to its log."""
    parser = argparse.ArgumentParser(prog=MODULE)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args(argv)
    clock = SystemClock()
    log = _printer(clock)
    previous = signal.signal(signal.SIGTERM, _stopped)
    try:
        watch(
            Store(args.home),
            args.label,
            args.instance,
            args.deadline,
            clock=clock,
            client=VastaiClient(),
            log=log,
            hold=_ignore_stop,
        )
    except Stopped:
        log("stopped by vastgpu: the instance was destroyed by down or the end of run-all")
    except Exception as e:  # after the destroy: a ledger problem, logged for the owner
        log(f"error: {type(e).__name__}: {e}")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


# starting and stopping it ---------------------------------------------------------


def command(store: Store, state: InstanceState, deadline: datetime) -> list[str]:
    """`caffeinate -i` around the watcher where there is one (macOS). -P keeps the working
    directory out of sys.path."""
    argv = [
        sys.executable, "-P", "-m", MODULE,
        "--home", str(store.home),
        "--label", state.label,
        "--instance", str(state.instance_id),
        "--deadline", utc(deadline),
    ]  # fmt: skip
    caffeinate = shutil.which("caffeinate")
    return [caffeinate, "-i", *argv] if caffeinate else argv


def _ps(*args: str) -> str:
    """`ps -ww <args>`; empty when there is no such process (or no ps)."""
    try:
        out = subprocess.run(
            ["ps", "-ww", *args], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip()


def is_watcher(pid: int, instance_id: int) -> bool:
    """pid runs this instance's watcher, and is not a later process that reused the pid."""
    line = _ps("-o", "command=", "-p", str(pid))
    return (
        MODULE in line.split() and re.search(rf"--instance {instance_id}(\s|$)", line) is not None
    )


def _alive(pid: int) -> bool:
    stat = _ps("-o", "stat=", "-p", str(pid))
    return bool(stat) and not stat.startswith("Z")  # a zombie has exited


def _group_alive(pgid: int) -> bool:
    """Any process of the group (caffeinate, the watcher under it) still running."""
    for line in _ps("-ax", "-o", "pgid=,stat=").splitlines():
        group, _, stat = line.strip().partition(" ")
        if group == str(pgid) and not stat.strip().startswith("Z"):
            return True
    return False


# Processes this one started, kept so they are reaped here (and not reported as still
# running when the Popen object is collected).
_started: list[subprocess.Popen[Any]] = []


def _exited(pid: int, timeout: float) -> bool:
    """Wait until no process of pid's group runs, reaping the one this process started."""
    until = time.monotonic() + timeout
    while True:
        for proc in [p for p in _started if p.pid == pid]:
            if proc.poll() is not None:
                _started.remove(proc)
        if not _group_alive(pid):
            return True
        if time.monotonic() > until:
            return False
        time.sleep(0.05)


def _signal_group(pid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, sig)


class ProcessWatcher:
    """The real watcher: a detached process per instance, in its own session."""

    def start(self, store: Store, state: InstanceState, deadline: datetime) -> int:
        """Start it and wait until it logs that it is watching; its pid (and process group)."""
        store.ensure()
        path = log_path(store, state.label, state.instance_id)
        with path.open("a") as out:
            try:
                proc = subprocess.Popen(
                    command(store, state, deadline),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    cwd=store.home,
                    start_new_session=True,
                )
            except OSError as e:
                raise VastgpuError(f"could not start the Mac watchdog: {e}") from None
        _started.append(proc)
        marker = f"{WATCHING} {state.instance_id} "
        until = time.monotonic() + READY_TIMEOUT_S
        while marker not in path.read_text(errors="replace"):
            if proc.poll() is not None:
                raise VastgpuError(
                    f"the Mac watchdog exited {proc.returncode} as it started; log: {path}"
                )
            if time.monotonic() > until:
                _signal_group(proc.pid, signal.SIGKILL)
                raise VastgpuError(
                    f"the Mac watchdog did not start within {READY_TIMEOUT_S:.0f} s; log: {path}"
                )
            time.sleep(0.05)
        return proc.pid

    def running(self, state: InstanceState) -> bool:
        """The state's watcher still runs (a reboot ends it)."""
        pid = state.watchdog_pid
        return pid is not None and is_watcher(pid, state.instance_id) and _alive(pid)

    def stop(self, state: InstanceState) -> bool:
        """End the watcher's process group (the watcher and its caffeinate); False when it was
        not running. SIGTERM lets it finish a ledger write it began; SIGKILL if it hangs."""
        pid = state.watchdog_pid
        if pid is None or not is_watcher(pid, state.instance_id):
            return False
        _signal_group(pid, signal.SIGTERM)
        if not _exited(pid, STOP_TIMEOUT_S):
            _signal_group(pid, signal.SIGKILL)
            _exited(pid, STOP_TIMEOUT_S)
        return True


if __name__ == "__main__":
    raise SystemExit(main())
