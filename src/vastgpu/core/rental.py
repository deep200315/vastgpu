"""The rental lifecycle: up, push, run, pull, down, and run-all, which always ends in down."""

import contextlib
import fcntl
import os
import secrets
import shlex
import shutil
import signal
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import FrameType

from vastgpu.config import Settings
from vastgpu.core import billing, mac_watchdog, remote, remote_run, vastai, watchdog
from vastgpu.core.clock import Clock, SystemClock
from vastgpu.core.mac_watchdog import ProcessWatcher, Watcher
from vastgpu.core.project import (
    bandwidth_usd,
    estimate_usd,
    fill_env,
    get_any_stage,
    get_stage,
    offer_problems,
    stage_query,
)
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastaiError, VastgpuError
from vastgpu.schemas.project import ProjectConfig, Stage
from vastgpu.schemas.records import DownRecord, InstanceState, UpRecord
from vastgpu.schemas.vast import Instance, Offer

# "if actual_status becomes exited, unknown, or offline it will never reach running"
# (docs.vast.ai/api-reference/instances/show-instance, "Key Quirks").
DEAD_STATUSES = {"exited", "unknown", "offline"}


def say(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class ArmError(VastgpuError):
    """The instance runs but its watchdog did not arm: worth a look inside before destroying."""


class Interrupted(BaseException):
    """SIGINT/SIGTERM during run-all, turned into an exception so `finally` runs."""


@dataclass(frozen=True)
class Ctx:
    project_dir: Path
    config: ProjectConfig
    settings: Settings
    store: Store
    clock: Clock = field(default_factory=SystemClock)
    watcher: Watcher = field(default_factory=ProcessWatcher)

    def stage(self, name: str) -> Stage:
        return get_stage(self.config, name)

    def label(self, stage: str) -> str:
        get_any_stage(self.config, stage)  # any backend: the name must exist
        return self.config.label(stage)

    def known_hosts(self, instance_id: int) -> Path:
        self.store.ensure()
        return self.store.known_hosts_dir / str(instance_id)

    def ssh(self, state: InstanceState, command: str) -> list[str]:
        host, port = vastai.ssh_url(state.instance_id)
        return remote.ssh_argv(host, port, self.known_hosts(state.instance_id), command)

    def require_state(self, label: str) -> InstanceState:
        state = self.store.read_state(label)
        if state is None:
            raise VastgpuError(f"no instance recorded for {label}; run `up` first")
        return state


def timeouts(settings: Settings, vm: bool) -> tuple[float, float]:
    """The boot and arm timeouts for a VM or a container."""
    if vm:
        return settings.vm_boot_timeout_s, settings.vm_arm_timeout_s
    return settings.boot_timeout_s, settings.arm_timeout_s


def _update(ctx: Ctx, state: InstanceState, **changes: object) -> InstanceState:
    state = state.model_copy(update=changes)
    ctx.store.write_state(state)
    return state


def ledger_line(rec: DownRecord) -> str:
    return (
        f"ledger: {rec.label} instance {rec.instance_id} ${rec.dph:.4f}/h "
        f"{rec.started_at:%Y-%m-%d %H:%M} -> {rec.ended_at:%Y-%m-%d %H:%M} UTC "
        f"{rec.hours:.3f} h ${rec.cost:.2f}"
    )


# offers ---------------------------------------------------------------------


def find_offers(ctx: Ctx, stage_name: str, limit: int) -> list[Offer]:
    """One search per gpu_name, merged, cheapest first by estimated total (estimate_usd)."""
    stage = ctx.stage(stage_name)
    offers: list[Offer] = []
    for name in stage.gpu_names:
        offers += vastai.search_offers(stage_query(stage, name), limit, stage.disk_gb)
    return sorted(offers, key=lambda o: (estimate_usd(stage, o, stage.max_hours), o.dph))[:limit]


# How many offers per gpu_name a re-check or --cheapest reads.
RECHECK_LIMIT = 200
# How many of the cheapest fitting offers --cheapest tries when vast.ai refuses one.
CHEAPEST_TRIES = 3


def _search(stage: Stage) -> dict[int, Offer]:
    """The offers the stage's query lists now, by id: the same searches `offers` runs. Never an
    `id=` term: vast.ai's search answers [] to any query with one."""
    return {
        o.id: o
        for name in stage.gpu_names
        for o in vastai.search_offers(stage_query(stage, name), RECHECK_LIMIT, stage.disk_gb)
    }


def recheck_offer(stage: Stage, offer_id: int, max_dph: float) -> Offer | None:
    """The chosen offer from a fresh search, checked against the stage and --max-dph; None when
    this search's sample does not include it. vast.ai returns a different sample of offer ids on
    every search (2026-11-03: two identical searches 1 s apart shared 19 of 39 ids, and one
    machine came back under a new id), so a missing id does not mean a gone offer. Then create
    decides (--cancel-unavail refuses a gone offer), and the instance itself is checked."""
    offer = _search(stage).get(offer_id)
    if offer is None:
        return None
    problems = offer_problems(stage, offer, max_dph)
    if problems:
        raise VastgpuError(f"offer {offer_id} does not fit: " + "; ".join(problems))
    return offer


def cheapest_offers(stage: Stage, max_dph: float, hours: float | None = None) -> list[Offer]:
    """Every offer the stage's query lists now that fits the stage and --max-dph, cheapest
    first by estimated total: dph for `hours` (default the stage's max_hours) plus the
    stage's expected bandwidth at each host's price."""
    h = stage.max_hours if hours is None else hours
    found = sorted(_search(stage).values(), key=lambda o: (estimate_usd(stage, o, h), o.dph))
    return [o for o in found if not offer_problems(stage, o, max_dph)]


def _rejected(e: VastaiError) -> bool:
    """vast.ai answered the create with a client error: nothing was created."""
    return e.status_code is not None and 400 <= e.status_code < 500


# up -------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """A checked rental, not yet created: the stage, its deadline and the offers to try."""

    stage: Stage
    label: str
    hours: float
    max_dph: float
    candidates: list[tuple[int, Offer | None]]


def plan_up(
    ctx: Ctx,
    stage_name: str,
    offer_id: int | None,
    max_dph: float,
    max_hours: float | None,
    cheapest: bool = False,
) -> Plan:
    """Check the arguments, pick the offer (or with cheapest the cheapest fitting offers now)
    and print what the rental costs. Nothing is created."""
    stage = ctx.stage(stage_name)
    label = ctx.label(stage_name)
    hours = stage.max_hours if max_hours is None else max_hours
    if hours <= 0 or max_dph <= 0:
        raise VastgpuError("--max-hours and --max-dph must be positive")
    if hours > stage.max_hours:
        raise VastgpuError(
            f"--max-hours {hours:g} is above stage {stage.name}'s max_hours {stage.max_hours:g}"
        )
    if cheapest == (offer_id is not None):
        raise VastgpuError("give exactly one of --offer and --cheapest")
    mac = stage.watchdog == "mac"
    if stage.vm and not mac:  # before renting anything: its watchdog cannot arm without the key
        watchdog.read_key(ctx.store.watchdog_key_path)
    existing = ctx.store.read_state(label)
    if existing is not None:
        raise VastgpuError(
            f"{label} already has instance {existing.instance_id} recorded in "
            f"{ctx.store.state_path(label)}; it may still be running (and billing). "
            f"Run `vastgpu --project {ctx.project_dir} down --stage {stage.name}` first."
        )

    candidates: list[tuple[int, Offer | None]]
    if cheapest:
        fitting = cheapest_offers(stage, max_dph, hours)
        if not fitting:
            raise VastgpuError(f"no offer fits stage {stage.name} at <= ${max_dph:.4f}/h now")
        candidates = [(o.id, o) for o in fitting[:CHEAPEST_TRIES]]
    else:
        assert offer_id is not None
        candidates = [(offer_id, recheck_offer(stage, offer_id, max_dph))]
    first_id, first = candidates[0]
    if first is not None:
        say(
            f"offer {first.id}: {first.num_gpus}x {first.gpu_name}, ${first.dph:.4f}/h (priced "
            f"with {stage.disk_gb} GB disk), CUDA {first.cuda:g}, {first.geolocation or '?'}"
        )
        say(
            f"cost estimate: ${first.dph:.4f}/h x {hours:g} h = ${first.dph * hours:.2f}, the "
            f"most this rental can cost in GPU and disk time before the watchdog destroys it "
            + (
                "(its clock starts at create)"
                if mac
                else "(its clock starts when it arms, a few minutes after create)"
            )
        )
        say(_bandwidth_line(stage, first))
    else:
        say(
            f"offer {first_id} is not in this search's sample (vast.ai samples offers "
            f"differently on every search); renting it anyway: create refuses a gone offer, and "
            f"the instance's real price and GPU are checked before anything runs"
        )
        say(f"cost ceiling: ${max_dph:.4f}/h (--max-dph) x {hours:g} h = ${max_dph * hours:.2f}")
    if mac:
        say(mac_preamble(stage, hours))
    return Plan(stage, label, hours, max_dph, candidates)


def mac_preamble(stage: Stage, hours: float) -> str:
    caffeinate = shutil.which("caffeinate")
    return (
        f"watchdog: on this Mac, not in the instance. Stage {stage.name} is protected ONLY "
        f"WHILE THIS MAC IS ON AND ONLINE: a process here destroys the instance {hours:g} h "
        f"after create, with your own vastai login. If this Mac is off, asleep or offline "
        f"at that time, it destroys the instance only once the Mac is back; until then the "
        f"instance bills. "
        + (
            "caffeinate -i keeps the Mac from idle sleep until then (closing the lid still "
            "sleeps it)."
            if caffeinate
            else "There is no caffeinate here, so nothing keeps this machine awake."
        )
    )


def _bandwidth_line(stage: Stage, offer: Offer) -> str:
    """Bandwidth is billed per GB on top of dph, so no watchdog bounds it."""

    def price(p: float | None) -> str:
        return "?" if p is None else f"${p:.4f}"

    return (
        f"bandwidth, billed on top: {price(offer.inet_down_cost)}/GB down, "
        f"{price(offer.inet_up_cost)}/GB up; the stage expects {stage.expected_download_gb:g} GB "
        f"down and {stage.expected_upload_gb:g} GB up, about ${bandwidth_usd(stage, offer):.2f}"
    )


def create(ctx: Ctx, plan: Plan, pair: str | None = None) -> tuple[InstanceState, bool]:
    """Create the instance (trying the next candidate when vast.ai refuses one) and record its
    state. Returns the state and whether its GPU still needs checking (an offer no search
    showed). Nothing is left behind when this raises."""
    stage, label = plan.stage, plan.label
    ctx.store.ensure()
    onstart = ctx.store.tmp_dir / f"onstart-{label}.sh"
    mac = stage.watchdog == "mac"
    onstart.write_text(
        watchdog.render_none(label)
        if mac
        else watchdog.render(label, plan.hours, vm=bool(stage.vm))
    )
    for n, candidate in enumerate(plan.candidates, start=1):
        chosen_id = candidate[0]
        say(f"creating instance from offer {chosen_id} ({stage.image}, {stage.disk_gb} GB disk)")
        try:
            instance_id = vastai.create_instance(
                chosen_id, stage.image, stage.disk_gb, label, str(onstart)
            )
            break
        except VastaiError as e:
            if e.status_code is None:
                raise VastgpuError(
                    f"{e}\nThe create may still have gone through: check `vastai show "
                    f"instances` for label {label} and destroy it if it is there."
                ) from None
            if _rejected(e) and n < len(plan.candidates):
                warn(f"vast.ai refused offer {chosen_id} ({e}); trying the next cheapest")
                continue
            if _rejected(e):
                raise VastgpuError(
                    f"vast.ai refused to create from offer {chosen_id}, so nothing was rented "
                    f"(gone, or no longer rentable): {e}"
                ) from None
            raise
    chosen_id, offer = candidate
    state = InstanceState(
        project=ctx.config.project,
        stage=stage.name,
        label=label,
        project_dir=str(ctx.project_dir),
        instance_id=instance_id,
        offer_id=chosen_id,
        started_at=ctx.clock.now(),
        max_dph=plan.max_dph,
        max_hours=plan.hours,
        image=stage.image,
        gpu_name=offer.gpu_name if offer else None,
        num_gpus=offer.num_gpus if offer else None,
        vm=bool(stage.vm),
        pair=pair,
        watchdog=stage.watchdog,
        phase="created",
        boot_timeout_s=timeouts(ctx.settings, bool(stage.vm))[0],
        arm_timeout_s=timeouts(ctx.settings, bool(stage.vm))[1],
    )
    ctx.store.write_state(state)
    say(f"created instance {instance_id} ({label}); state: {ctx.store.state_path(label)}")
    if mac:
        state = _start_mac_watchdog(ctx, state)
    return state, offer is None


def _start_mac_watchdog(ctx: Ctx, state: InstanceState) -> InstanceState:
    """Right after create, as billing starts there: the Mac watchdog, its pid and deadline in
    the state file. If it does not start, the instance is destroyed at once."""
    deadline = state.started_at + timedelta(hours=state.max_hours)
    try:
        pid = ctx.watcher.start(ctx.store, state, deadline)
    except (VastgpuError, OSError) as e:
        warn(f"{e}; destroying instance {state.instance_id}")
        destroy_and_close(ctx, state, f"up failed: {e}")
        raise
    state = state.model_copy(update={"watchdog_pid": pid, "deadline_utc": deadline})
    ctx.store.write_state(state)
    log = mac_watchdog.log_path(ctx.store, state.label, state.instance_id)
    say(
        f"Mac watchdog started (pid {pid}): it destroys instance {state.instance_id} at "
        f"{utc(deadline)} unless down does first; log: {log}"
    )
    return state


def fail_up(ctx: Ctx, state: InstanceState, error: BaseException) -> None:
    """After a failed bring_up: keep diagnostics when the watchdog did not arm, then destroy."""
    reason = f"up failed: {error or type(error).__name__}"
    if isinstance(error, ArmError):
        save_diagnostics(ctx, ctx.store.read_state(state.label) or state, str(error))
    warn(f"{reason}; destroying instance {state.instance_id}")
    destroy_and_close(ctx, ctx.store.read_state(state.label) or state, reason)


def up(
    ctx: Ctx,
    stage_name: str,
    offer_id: int | None,
    max_dph: float,
    max_hours: float | None,
    yes: bool,
    cheapest: bool = False,
) -> InstanceState:
    """Rent one instance: the offer given, or with cheapest the cheapest fitting offer now
    (trying the next ones when vast.ai refuses one)."""
    plan = plan_up(ctx, stage_name, offer_id, max_dph, max_hours, cheapest)
    if not yes:
        raise VastgpuError("refusing to rent without --yes: creating an instance is a purchase")
    state, verify_gpu = create(ctx, plan)
    try:
        return bring_up(ctx, state, verify_gpu=verify_gpu)
    except BaseException as e:
        fail_up(ctx, state, e)
        raise


def save_diagnostics(ctx: Ctx, state: InstanceState, reason: str) -> None:
    """Before destroying an instance whose watchdog did not arm: its watchdog log, disk and
    tools, into logs/ and the console. Bounded, and never in the way of the destroy."""
    stamp = f"{ctx.clock.now():%Y%m%dT%H%M%SZ}"
    path = ctx.store.logs_dir / f"{state.label}-{state.instance_id}-up-failed-{stamp}.log"
    try:
        code, out, err = remote.ssh_capture(
            ctx.ssh(state, watchdog.diagnostics_command()), timeout=90
        )
        text = out + (f"\n== ssh exit {code}\n{err}" if code or err.strip() else "")
    except VastgpuError as e:  # ssh missing or ssh-url failed
        text = f"could not collect diagnostics: {e}"
    ctx.store.ensure()
    path.write_text(f"instance {state.instance_id} ({state.label}): {reason}\n\n{text}")
    warn(f"diagnostics from instance {state.instance_id}: {path}")
    for line in text.strip().splitlines()[-40:]:
        warn(f"  | {line}")


def _check_gpu(ctx: Ctx, state: InstanceState, inst: Instance) -> InstanceState:
    """For an offer no search showed: the instance must be the stage's GPU, and its count."""
    stage = ctx.stage(state.stage)
    names = {n.replace("_", " ") for n in stage.gpu_names}
    if inst.gpu_name is None or inst.num_gpus is None:
        warn("warning: the instance does not report its GPU, so it could not be checked")
        return state
    if inst.gpu_name not in names or inst.num_gpus != stage.num_gpus:
        raise VastgpuError(
            f"instance is {inst.num_gpus}x {inst.gpu_name}, not {stage.num_gpus}x of "
            f"{sorted(names)}: the offer id named another machine"
        )
    state = state.model_copy(update={"gpu_name": inst.gpu_name, "num_gpus": inst.num_gpus})
    ctx.store.write_state(state)
    return state


def _record_price(ctx: Ctx, state: InstanceState, dph: float) -> InstanceState:
    state = state.model_copy(update={"dph": dph})
    ctx.store.write_state(state)
    ctx.store.append(UpRecord.open(state, dph))
    return state


def bring_up(ctx: Ctx, state: InstanceState, verify_gpu: bool = False) -> InstanceState:
    """Wait for running (the boot timeout counts from create, also when resume carries on
    after the Mac died), then for the watchdog to arm (or, Mac-watched, for SSH)."""
    poll = ctx.settings.poll_seconds
    boot_timeout, arm_timeout = timeouts(ctx.settings, state.vm)
    if state.boot_timeout_s is not None:
        boot_timeout = state.boot_timeout_s
    if state.arm_timeout_s is not None:
        arm_timeout = state.arm_timeout_s
    since_create = max(0.0, (ctx.clock.now() - state.started_at).total_seconds())
    deadline = ctx.clock.monotonic() + boot_timeout - since_create
    while True:
        inst = vastai.show_instance(state.instance_id)
        if inst is None:
            raise VastgpuError(f"instance {state.instance_id} vanished while starting")
        if state.dph is None:
            if verify_gpu:
                state = _check_gpu(ctx, state, inst)
            state = _record_price(ctx, state, inst.dph)
            say(f"real price read back from the instance: ${inst.dph:.4f}/h")
            if inst.dph > state.max_dph:
                raise VastgpuError(
                    f"real dph ${inst.dph:.4f}/h is above --max-dph ${state.max_dph:.4f}/h"
                )
        if inst.status == "running":
            break
        if inst.status in DEAD_STATUSES:
            raise VastgpuError(f"instance status is {inst.status!r}; it will never reach running")
        if ctx.clock.monotonic() > deadline:
            raise VastgpuError(f"not running {boot_timeout:.0f}s after create")
        say(f"waiting: status {inst.status}")
        ctx.clock.sleep(poll)

    if state.vm:
        settle_host_key(ctx, state, arm_timeout)
    if state.watchdog == "mac":
        _wait_ssh(ctx, state, arm_timeout)
        state = _update(ctx, state, phase="up")
        say(
            f"SSH answers. The Mac watchdog (pid {state.watchdog_pid}) destroys instance "
            f"{state.instance_id} at {utc(state.deadline_utc)}. Next: push, run, pull, down."
        )
        return state
    say("running; waiting for SSH and the watchdog's armed line")
    probe = watchdog.armed_probe(state.max_hours)
    deadline = ctx.clock.monotonic() + arm_timeout
    last = "no answer yet"
    delivered = not state.vm
    while True:
        if not delivered:
            try:
                _deliver_credentials(ctx, state)
                delivered = True
                say("VM: handed the watchdog its instance id and the destroy-only key over ssh")
            except VastgpuError as e:
                last = f"could not hand the VM its watchdog credentials yet: {e}"
        try:
            code, out, err = (
                remote.ssh_capture(ctx.ssh(state, probe), timeout=60) if delivered else (1, "", "")
            )
            answer = out.strip()
            if code == 0 and answer == watchdog.ARMED:
                break
            if code == 0 and answer == watchdog.NOT_ARMED:
                raise ArmError("the watchdog gave up and logged NOT ARMED")
            if delivered:
                last = (
                    "ssh ran; the watchdog has not armed yet"
                    if code == 0
                    else f"ssh exited {code}: {err.strip()[-200:] or 'no message'}"
                )
        except VastaiError as e:
            last = str(e)
        if ctx.clock.monotonic() > deadline:
            raise ArmError(f"watchdog not armed after {arm_timeout:.0f}s ({last})")
        ctx.clock.sleep(poll)
    state = _update(ctx, _record_deadline(ctx, state), phase="up")
    say(
        f"watchdog armed: instance {state.instance_id} destroys itself after "
        f"{state.max_hours:g} h. Next: push, run, pull, down."
    )
    return state


# A VM can answer ssh while it boots with one host key and come back with another once its first
# boot makes new ones (cloud-init): runner 59091621 (2026-11-04) answered ssh with one key, and
# its next connection a minute later met another ("Host key for [76.71.171.67]:14370 has
# changed"). So a VM's host key is learnt in a file of its own while it boots, one change is
# allowed there (logged with both fingerprints), and the key is pinned for every later
# connection only once the guest says it has booted. Checking is never turned off: accept-new
# refuses any change but that one, before the pin and after it.
BOOT_PROBE = (
    "if command -v cloud-init >/dev/null 2>&1; then "
    "echo \"cloud-init $(cloud-init status 2>/dev/null | sed -n 's/^status: //p')\"; fi; "
    'echo "systemd $(systemctl is-system-running 2>/dev/null)"'
)
BOOT_SETTLE_S = 900.0  # at most this long for the boot to finish; then pin what answers


def booted(out: str) -> tuple[bool, str]:
    """Whether BOOT_PROBE's answer says the guest has booted: systemd running (or degraded: a
    unit failed, the boot is over) and cloud-init, where there is one, finished."""
    systemd = cloud = None
    for line in out.splitlines():
        word, _, rest = line.strip().partition(" ")
        if word == "systemd":
            systemd = rest.strip()
        elif word == "cloud-init":
            cloud = rest.strip()
    done = (not systemd or systemd in ("running", "degraded")) and (
        cloud is None or cloud in ("done", "error", "disabled")
    )
    return done, f"systemd {systemd or 'absent'}, cloud-init {cloud or 'absent'}"


def settle_host_key(ctx: Ctx, state: InstanceState, budget: float) -> None:
    """For a VM: learn its host key while it boots, allowing one change, and pin it once the
    guest has booted (or after BOOT_SETTLE_S, if it answers but never says so)."""
    pinned = ctx.known_hosts(state.instance_id)
    learning = pinned.with_name(f"{state.instance_id}.boot")
    pinned.unlink(missing_ok=True)  # nothing is trusted from before the boot finished
    learning.unlink(missing_ok=True)
    name = f"instance {state.instance_id}"
    deadline = ctx.clock.monotonic() + min(budget, BOOT_SETTLE_S)
    changed, answered, last = False, False, "no answer yet"
    say("running; waiting for the VM to finish booting before pinning its host key")
    while True:
        try:
            host, port = vastai.ssh_url(state.instance_id)
            argv = remote.ssh_argv(host, port, learning, BOOT_PROBE)
            code, out, err = remote.ssh_capture(argv, timeout=60)
        except VastaiError as e:
            code, out, err = 255, "", str(e)
        new = remote.changed_host_key(err) if code != 0 else None
        if new is not None:
            old = ", ".join(remote.fingerprints(learning)) or "unknown"
            if changed:
                raise VastgpuError(
                    f"{name}: its host key changed a second time while it booted ({old} -> "
                    f"{new}); not trusting it"
                )
            changed = True
            warn(
                f"{name}: its host key changed while it booted ({old} -> {new}), as a VM's may "
                f"once when its first boot makes new keys; trusting the new one"
            )
            learning.unlink(missing_ok=True)
            continue
        if code == 0:
            answered = True
            done, what = booted(out)
            if done:
                os.replace(learning, pinned)
                say(f"VM booted ({what}); host key pinned: {_fp(pinned)}")
                return
            last = f"booting: {what}"
        else:
            last = f"ssh exited {code}: {err.strip()[-200:] or 'no message'}"
        if ctx.clock.monotonic() > deadline:
            if answered and learning.is_file():
                os.replace(learning, pinned)
                warn(
                    f"{name}: not booted after {min(budget, BOOT_SETTLE_S):.0f}s ({last}); "
                    f"pinning the host key it answers with now ({_fp(pinned)}); a later change "
                    f"still fails"
                )
                return
            raise VastgpuError(f"no SSH after {min(budget, BOOT_SETTLE_S):.0f}s ({last})")
        ctx.clock.sleep(ctx.settings.poll_seconds)


def _fp(known_hosts: Path) -> str:
    return ", ".join(remote.fingerprints(known_hosts)) or "recorded"


def _wait_ssh(ctx: Ctx, state: InstanceState, timeout: float) -> None:
    """For a Mac-watched VM: SSH answers (nothing inside it arms)."""
    deadline = ctx.clock.monotonic() + timeout
    say("running; waiting for SSH (the watchdog is on this Mac)")
    while True:
        try:
            code, _, err = remote.ssh_capture(ctx.ssh(state, "true"), timeout=60)
            if code == 0:
                return
            last = f"ssh exited {code}: {err.strip()[-200:] or 'no message'}"
        except VastaiError as e:
            last = str(e)
        if ctx.clock.monotonic() > deadline:
            raise VastgpuError(f"no SSH after {timeout:.0f}s ({last})")
        ctx.clock.sleep(ctx.settings.poll_seconds)


def _deliver_credentials(ctx: Ctx, state: InstanceState) -> None:
    """A VM's watchdog gets its instance id and the owner's destroy-only key over ssh, as vast.ai
    sets neither in a VM. The key goes on ssh's stdin, never a command line, and is not kept."""
    key = watchdog.read_key(ctx.store.watchdog_key_path)
    base = ctx.ssh(state, "true")
    cred = watchdog.CRED_DIR
    remote.ssh_write(base, str(state.instance_id).encode(), f"{cred}/{watchdog.ID_FILE}")
    remote.ssh_write(base, key, f"{cred}/{watchdog.KEY_FILE}")


def _record_deadline(ctx: Ctx, state: InstanceState) -> InstanceState:
    """The armed watchdog's deadline, for VASTGPU_DEADLINE_UTC; a warning when unreadable."""
    try:
        code, out, _ = remote.ssh_capture(ctx.ssh(state, watchdog.deadline_probe()), timeout=60)
    except VastgpuError:
        code, out = 1, ""
    deadline = watchdog.parse_deadline(out) if code == 0 else None
    if deadline is None:
        warn(f"warning: could not read instance {state.instance_id}'s watchdog deadline")
        return state
    state = state.model_copy(update={"deadline_utc": deadline})
    ctx.store.write_state(state)
    return state


# down -----------------------------------------------------------------------


def _wait_gone(ctx: Ctx, instance_id: int) -> None:
    deadline = ctx.clock.monotonic() + ctx.settings.destroy_timeout_s
    while True:
        inst = vastai.show_instance(instance_id)
        if inst is None or inst.cur_state == "unloaded":
            return
        if ctx.clock.monotonic() > deadline:
            raise VastgpuError(
                f"instance {instance_id} still shows status {inst.status!r} after destroy; "
                f"check https://cloud.vast.ai/instances/ and run down again"
            )
        ctx.clock.sleep(ctx.settings.poll_seconds)


def destroy_and_close(ctx: Ctx, state: InstanceState, reason: str) -> DownRecord | None:
    if state.dph is None:
        inst = vastai.show_instance(state.instance_id)
        if inst is not None:
            state = _record_price(ctx, state, inst.dph)
    # A 404 "Instance not found" means it is already gone.
    with contextlib.suppress(vastai.NotFound):
        vastai.destroy_instance(state.instance_id)
    _wait_gone(ctx, state.instance_id)
    if state.watchdog_pid is not None:  # only now: a failed destroy leaves it watching
        if ctx.watcher.stop(state):
            say(f"stopped the Mac watchdog (pid {state.watchdog_pid})")
        current = ctx.store.read_state(state.label)
        if current is None or current.instance_id != state.instance_id:
            return _closed_by_watchdog(ctx, state)  # it reached the deadline first
    ctx.store.clear_state(state.label)
    if state.dph is None:
        warn(
            f"instance {state.instance_id} is destroyed, but its price was never read back; "
            f"check the vast.ai billing page for what it cost"
        )
        return None
    record = DownRecord.close(state, state.dph, ctx.clock.now(), reason)
    ctx.store.append(record)
    return record


def _closed_by_watchdog(ctx: Ctx, state: InstanceState) -> DownRecord | None:
    say(f"the Mac watchdog destroyed instance {state.instance_id} and closed it in the ledger")
    downs = [
        r
        for r in ctx.store.records()
        if isinstance(r, DownRecord) and r.instance_id == state.instance_id
    ]
    return downs[-1] if downs else None


def down(ctx: Ctx, stage_name: str, reason: str = "down") -> DownRecord | None:
    state = ctx.require_state(ctx.label(stage_name))
    say(f"destroying instance {state.instance_id} ({state.label})")
    record = destroy_and_close(ctx, state, reason)
    say(f"instance {state.instance_id} is gone")
    if record is not None:
        say(ledger_line(record))
    return record


# push / run / pull ------------------------------------------------------------


def push(ctx: Ctx, stage_name: str) -> InstanceState:
    state = ctx.require_state(ctx.label(stage_name))
    repos = [(ctx.config.project, ctx.project_dir, ctx.config.remote_dir)] + [
        (r.name, (ctx.project_dir / r.path).resolve(), r.remote_dir) for r in ctx.config.extra_repos
    ]
    # Refuse before shipping anything if any repo is dirty.
    shas = [remote.require_clean(path) for _, path, _ in repos]
    ctx.store.ensure()
    ssh_base = ctx.ssh(state, "true")
    with tempfile.TemporaryDirectory(dir=ctx.store.tmp_dir) as tmp:
        for (name, path, remote_dir), sha in zip(repos, shas, strict=True):
            local = Path(tmp) / f"vastgpu-{name}-{sha[:12]}.tar"
            remote.archive(path, local, gzip=False)  # plain tar: the instance needs only tar
            say(f"pushing {path} @ {sha[:12]} -> {remote_dir}")
            remote.ssh_push(ssh_base, local, remote_dir)
    state = state.model_copy(
        update={
            "phase": "pushed",
            "git_commit": shas[0],
            "extra_commits": {
                r.name: sha for r, sha in zip(ctx.config.extra_repos, shas[1:], strict=True)
            },
        }
    )
    ctx.store.write_state(state)
    say(f"pushed {ctx.config.project} @ {shas[0]}")
    return state


def run_env(ctx: Ctx, stage: Stage, state: InstanceState, git_commit: str) -> dict[str, str]:
    assert state.dph is not None
    env = {
        "VASTGPU_PROVIDER": "vast.ai",
        "VASTGPU_INSTANCE_ID": str(state.instance_id),
        "VASTGPU_OFFER_ID": str(state.offer_id),
        "VASTGPU_LABEL": state.label,
        "VASTGPU_DPH": str(state.dph),
        "VASTGPU_GIT_COMMIT": git_commit,
        "VASTGPU_EXTRA_COMMITS": ",".join(
            f"{r.name}={state.extra_commits[r.name]}" for r in ctx.config.extra_repos
        ),
        "VASTGPU_IMAGE": state.image or stage.image,
        "VASTGPU_GPU_NAME": state.gpu_name or "",
        "VASTGPU_NUM_GPUS": "" if state.num_gpus is None else str(state.num_gpus),
        "VASTGPU_DEADLINE_UTC": utc(state.deadline_utc),
    }
    values = {
        "dph": env["VASTGPU_DPH"],
        "instance_id": env["VASTGPU_INSTANCE_ID"],
        "offer_id": env["VASTGPU_OFFER_ID"],
        "label": state.label,
        "git_commit": git_commit,
        "date": ctx.clock.now().strftime("%Y-%m-%d"),
        "image": env["VASTGPU_IMAGE"],
        "gpu_name": env["VASTGPU_GPU_NAME"],
    }
    return env | fill_env(stage, values)


def utc(when: datetime | None) -> str:
    return "" if when is None else f"{when.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"


def run(
    ctx: Ctx,
    stage_name: str,
    extra_env: dict[str, str] | None = None,
    around: tuple[str, str] | None = None,
    *,
    attach: bool = False,
) -> int:
    """setup then run on the instance, detached (remote_run), so it keeps going if this Mac
    stops; polls until it ends. Returns its exit code, or 1 if it died without one. extra_env
    is exported too, and around is shell run before the stage's run (it must succeed) and
    after it, whatever the run's exit code. attach: wait for the run the state file records
    (starting it if the instance never got it) instead of starting another."""
    stage = ctx.stage(stage_name)
    state = ctx.require_state(ctx.label(stage_name))
    if state.dph is None:
        raise VastgpuError(f"{state.label}: the instance price was never read back; run down")
    if state.git_commit is None:
        raise VastgpuError(f"nothing pushed to instance {state.instance_id}; run push first")
    missing = [r.name for r in ctx.config.extra_repos if r.name not in state.extra_commits]
    if missing:
        raise VastgpuError(f"extra repos {missing} were not pushed; run push again")
    env = run_env(ctx, stage, state, state.git_commit) | (extra_env or {})
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    body = f"( {stage.run} )"
    if around is not None:
        before, after = around
        body = f"{before} && {{ {body}; code=$?; {after}; exit $code; }}"
    command = (
        f"export {exports} && cd {shlex.quote(ctx.config.remote_dir)} "
        f"&& ( {stage.setup} ) && {body}"
    )

    def ssh(remote_command: str) -> list[str]:
        return ctx.ssh(state, remote_command)

    start: Callable[[], None] | None = None
    if attach and state.phase == "running" and state.run_id is not None:
        run_id = state.run_id
        start = lambda: remote_run.launch(ssh, run_id, command)  # noqa: E731
        say(f"re-attaching to run {run_id} of {stage.name} on instance {state.instance_id}")
    else:
        run_id = f"{ctx.clock.now():%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
        state = _update(ctx, state, phase="running", run_id=run_id, run_exit=None)
        remote_run.launch(ssh, run_id, command)
        say(
            f"started {stage.name} on instance {state.instance_id} as run {run_id}, detached: "
            f"it goes on if this Mac stops (`vastgpu resume` re-attaches)"
        )
    log = ctx.store.logs_dir / f"{state.label}-{state.instance_id}-{run_id}.log"
    say(f"waiting for run {run_id}; log: {log}")
    code = remote_run.wait(
        ssh,
        run_id,
        log,
        clock=ctx.clock,
        poll_s=ctx.settings.run_poll_seconds,
        box_gone=lambda: instance_gone(ctx, state),
        warn=warn,
        start=start,
    )
    _update(ctx, ctx.require_state(state.label), phase="ran", run_exit=code)
    if code is None:
        warn(
            f"run {run_id} on instance {state.instance_id} died without an exit code (the "
            f"instance restarted, or its process was killed); log: {log}"
        )
        return 1
    say(f"remote exit code {code}; log: {log}")
    return code


def instance_gone(ctx: Ctx, state: InstanceState) -> bool:
    """vast.ai says the instance no longer exists. An error asking counts as not gone."""
    try:
        inst = vastai.show_instance(state.instance_id)
    except VastaiError:
        return False
    return inst is None or inst.cur_state == "unloaded"


def pull(ctx: Ctx, stage_name: str) -> list[str]:
    """Copy each results path back; return the paths that came back missing or partial."""
    stage = ctx.stage(stage_name)
    state = ctx.require_state(ctx.label(stage_name))
    missing = []
    ssh_base = ctx.ssh(state, "true")
    ctx.store.ensure()
    for path in stage.results:
        local = ctx.project_dir / path
        problem = remote.ssh_pull(
            ssh_base, ctx.config.remote_dir, path, ctx.project_dir, ctx.store.tmp_dir
        )
        if problem is not None or not local.exists():
            warn(
                f"warning: results path {path!r} did not come back "
                f"({problem or 'nothing was unpacked'})"
            )
            missing.append(path)
        else:
            say(f"pulled {path} -> {local}")
    _update(ctx, ctx.require_state(state.label), phase="pulled")
    return missing


# run-all --------------------------------------------------------------------


def _raise_interrupted(signum: int, frame: FrameType | None) -> None:
    raise Interrupted(signal.Signals(signum).name)


def _hold_on(signum: int, frame: FrameType | None) -> None:
    warn(f"{signal.Signals(signum).name} ignored: still destroying the instance, please wait")


@contextlib.contextmanager
def guarded_signals() -> Iterator[Callable[[], None]]:
    """SIGINT and SIGTERM raise Interrupted inside the block, so `finally` runs. Calling the
    function it yields makes them wait instead, for the destroy; the old handlers come back
    at the end."""
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        signal.signal(sig, _raise_interrupted)

    def hold() -> None:
        for sig in signals:
            signal.signal(sig, _hold_on)

    try:
        yield hold
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def last_down(ctx: Ctx, label: str, since: datetime) -> DownRecord | None:
    downs = [
        r
        for r in ctx.store.records()
        if isinstance(r, DownRecord) and r.label == label and r.ended_at >= since
    ]
    return downs[-1] if downs else None


@contextlib.contextmanager
def driving(ctx: Ctx, labels: Sequence[str]) -> Iterator[None]:
    """One vastgpu drives a rental at a time: a second run-all or resume of it refuses. The lock
    (flock on instances/<label>.lock) ends with its process, so a power cut frees it."""
    ctx.store.ensure()
    held = []
    try:
        for label in labels:
            f = ctx.store.lock_path(label).open("a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                raise VastgpuError(
                    f"another vastgpu is driving {label} right now (its run-all or resume); "
                    f"let it finish, or stop it first"
                ) from None
            held.append(f)
        yield
    finally:
        for f in held:
            f.close()  # closing releases the lock


def run_code(state: InstanceState | None) -> int:
    """The run's exit code once known; 1 when it never ran, or died without one."""
    if state is None or state.phase not in ("ran", "pulled") or state.run_exit is None:
        return 1
    return state.run_exit


def drive(ctx: Ctx, stage_name: str) -> int:
    """Carry a rental on from its recorded phase: bring it up (created), push (up), run or
    re-attach to its run (pushed, running). Returns the run's exit code; pulling and down are
    the caller's, as they run on every exit path."""
    label = ctx.label(stage_name)
    state = ctx.require_state(label)
    if state.phase == "created":
        state = bring_up_or_diagnose(ctx, state)
    if state.phase == "up":
        state = push(ctx, stage_name)
    if state.phase in ("pushed", "running"):
        run(ctx, stage_name, attach=True)
    return run_code(ctx.store.read_state(label))


def bring_up_or_diagnose(ctx: Ctx, state: InstanceState) -> InstanceState:
    """bring_up, keeping the watchdog's diagnostics when it did not arm."""
    try:
        return bring_up(ctx, state, verify_gpu=state.gpu_name is None)
    except ArmError as e:
        save_diagnostics(ctx, ctx.store.read_state(state.label) or state, str(e))
        raise


def pull_rest(ctx: Ctx, stage_names: Sequence[str], code: int) -> int:
    """Pull every side that was pushed and not pulled yet: after its run, also a failed one."""
    for name in stage_names:
        state = ctx.store.read_state(ctx.label(name))
        if state is not None and state.phase in ("pushed", "running", "ran"):
            code = pull_after_run(ctx, name, code)
    return code


def rewatch(ctx: Ctx, state: InstanceState) -> InstanceState:
    """A Mac watchdog dies with the Mac: start it again, for the same deadline."""
    deadline = state.deadline_utc
    if state.watchdog != "mac" or deadline is None or ctx.watcher.running(state):
        return state
    if ctx.clock.now() >= deadline:
        return state  # past its deadline: the sweep destroys it
    pid = ctx.watcher.start(ctx.store, state, deadline)
    state = _update(ctx, state, watchdog_pid=pid)
    say(
        f"restarted the Mac watchdog (pid {pid}): it destroys instance {state.instance_id} at "
        f"{utc(deadline)}"
    )
    return state


def resumable(ctx: Ctx, state: InstanceState) -> InstanceState:
    if state.phase is None:
        raise VastgpuError(
            f"{state.label}'s state file was written by a vastgpu before 0.12.0, which did not "
            f"record how far a rental got; end it with `vastgpu --project {ctx.project_dir} "
            f"down --stage {state.stage}`"
        )
    return state


def run_all(
    ctx: Ctx,
    stage_name: str,
    offer_id: int | None,
    max_dph: float,
    max_hours: float | None,
    yes: bool,
    cheapest: bool = False,
) -> int:
    """up -> push -> run -> pull -> down. down runs on every exit path. When the stage already
    has a rental recorded (its vastgpu stopped: a power cut, a closed terminal), it resumes
    that one instead of renting another.

    The exit code is run's, 130 on SIGINT/SIGTERM, or 1 if another step failed.
    """
    label = ctx.label(stage_name)
    with driving(ctx, [label]):
        if ctx.store.read_state(label) is not None:
            say(f"{label} has a rental recorded already: resuming it, not renting another")
            return _resume(ctx, stage_name)
        began = ctx.clock.now()
        code = 1
        with guarded_signals() as hold:
            try:
                interrupted = False
                try:
                    plan = plan_up(ctx, stage_name, offer_id, max_dph, max_hours, cheapest)
                    if not yes:
                        raise VastgpuError(
                            "refusing to rent without --yes: creating an instance is a purchase"
                        )
                    create(ctx, plan)
                    code = drive(ctx, stage_name)
                except Interrupted as e:
                    warn(f"{e} received: cleaning up")
                    code, interrupted = 130, True
                except VastgpuError as e:
                    warn(f"error: {e}")
                    code = 1
                if not interrupted:  # pull even if run failed
                    code = pull_rest(ctx, [stage_name], code)
            finally:
                hold()
                code = final_down(ctx, stage_name, label, code)
        report_costs(ctx, [label], began, wait=code != 130)
        return code


def resume(ctx: Ctx, stage_name: str) -> int:
    """Carry on a rental whose vastgpu stopped (a power cut, a closed terminal): finish booting
    and arming, push, run or re-attach to its detached run, pull and down, on every exit path
    as run-all. A rental whose instance is gone is closed in the ledger."""
    with driving(ctx, [ctx.label(stage_name)]):
        return _resume(ctx, stage_name)


def _resume(ctx: Ctx, stage_name: str) -> int:
    label = ctx.label(stage_name)
    state = resumable(ctx, ctx.require_state(label))
    say(
        f"resuming {label}: instance {state.instance_id}, phase {state.phase}"
        + (f", deadline {utc(state.deadline_utc)}" if state.deadline_utc else "")
    )
    began = ctx.clock.now()
    code, reason = 1, None
    with guarded_signals() as hold:
        try:
            interrupted = gone = False
            try:
                if instance_gone(ctx, state):
                    gone = True
                    warn(
                        f"instance {state.instance_id} is gone (its watchdog or vast.ai "
                        f"destroyed it): closing its record"
                    )
                    code, reason = run_code(state), "resume: the instance was already gone"
                else:
                    rewatch(ctx, state)
                    code = drive(ctx, stage_name)
            except Interrupted as e:
                warn(f"{e} received: cleaning up")
                code, interrupted = 130, True
            except VastgpuError as e:
                warn(f"error: {e}")
                code = 1
            if not interrupted and not gone:
                code = pull_rest(ctx, [stage_name], code)
        finally:
            hold()
            code = final_down(ctx, stage_name, label, code, reason=reason or "resume")
    report_costs(ctx, [label], began, wait=code != 130)
    return code


def report_costs(
    ctx: Ctx, labels: Sequence[str], began: datetime, *, wait: bool = True
) -> list[DownRecord]:
    """After run-all's downs: each rental's ledger line, then what vast.ai billed (bandwidth
    and storage included), recorded in the ledger. A ledger or invoice problem here is only
    a warning: the instances are gone, and the run's exit code is the run's."""
    try:
        downs = [d for label in labels if (d := last_down(ctx, label, began)) is not None]
    except VastgpuError as e:
        warn(f"warning: could not read the ledger back: {e}")
        return []
    for d in downs:
        say(ledger_line(d))
    if not downs:
        return []
    billed, problem = billing.fetch_billed(  # after a signal: one read, no waiting
        downs,
        clock=ctx.clock,
        tries=ctx.settings.invoice_tries if wait else 1,
        wait_s=ctx.settings.invoice_wait_s,
    )
    billing.record_billed(ctx.store, downs, billed, ctx.clock)
    for d in downs:
        if d.instance_id in billed:
            say(f"{d.label}: {billing.describe(billed[d.instance_id], d.cost)}")
        else:
            why = f" ({problem})" if problem else ""
            say(
                f"{d.label}: not in vast.ai's invoices yet{why}; run `vastgpu ledger "
                f"--reconcile` later for the billed cost (bandwidth and storage included)"
            )
    return downs


def pull_after_run(ctx: Ctx, stage_name: str, code: int) -> int:
    """pull, keeping run's exit code; 130 if interrupted, at least 1 if pull failed."""
    try:
        pull(ctx, stage_name)
    except Interrupted as e:
        warn(f"{e} received during pull: cleaning up")
        return 130
    except VastgpuError as e:
        warn(f"error: pull failed: {e}")
        return code or 1
    return code


def final_down(ctx: Ctx, stage_name: str, label: str, code: int, reason: str = "run-all") -> int:
    for attempt in range(1, 4):
        if ctx.store.read_state(label) is None:
            return code
        try:
            down(ctx, stage_name, reason=f"{reason} (exit {code})")
            return code
        except VastgpuError as e:
            warn(f"error: down attempt {attempt} failed: {e}")
            ctx.clock.sleep(ctx.settings.poll_seconds)
    warn(
        f"INSTANCE MAY STILL BE RUNNING AND BILLING: run "
        f"`vastgpu --project {ctx.project_dir} down --stage {stage_name}` now"
    )
    state = ctx.store.read_state(label)
    if state is not None and state.watchdog_pid is not None:
        warn(
            f"The Mac watchdog (pid {state.watchdog_pid}) is still watching: it destroys "
            f"instance {state.instance_id} at {utc(state.deadline_utc)} while this Mac is on "
            f"and online"
        )
    return code or 1
