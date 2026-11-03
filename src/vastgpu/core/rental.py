"""The rental lifecycle: up, push, run, pull, down, and run-all, which always ends in down."""

import contextlib
import shlex
import signal
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import FrameType

from vastgpu.config import Settings
from vastgpu.core import remote, vastai, watchdog
from vastgpu.core.clock import Clock, SystemClock
from vastgpu.core.project import (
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
from vastgpu.schemas.vast import Offer

# "if actual_status becomes exited, unknown, or offline it will never reach running"
# (docs.vast.ai/api-reference/instances/show-instance, "Key Quirks").
DEAD_STATUSES = {"exited", "unknown", "offline"}


def say(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Interrupted(BaseException):
    """SIGINT/SIGTERM during run-all, turned into an exception so `finally` runs."""


@dataclass(frozen=True)
class Ctx:
    project_dir: Path
    config: ProjectConfig
    settings: Settings
    store: Store
    clock: Clock = field(default_factory=SystemClock)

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

    def scp(self, state: InstanceState, source: str, dest: str) -> list[str]:
        """scp between this Mac and a VM; `:path` on either side means the instance."""
        host, port = vastai.ssh_url(state.instance_id)

        def side(p: str) -> str:
            return f"root@{host}{p}" if p.startswith(":") else p

        return remote.scp_argv(port, self.known_hosts(state.instance_id), side(source), side(dest))

    def require_state(self, label: str) -> InstanceState:
        state = self.store.read_state(label)
        if state is None:
            raise VastgpuError(f"no instance recorded for {label}; run `up` first")
        return state


def ledger_line(rec: DownRecord) -> str:
    return (
        f"ledger: {rec.label} instance {rec.instance_id} ${rec.dph:.4f}/h "
        f"{rec.started_at:%Y-%m-%d %H:%M} -> {rec.ended_at:%Y-%m-%d %H:%M} UTC "
        f"{rec.hours:.3f} h ${rec.cost:.2f}"
    )


# offers ---------------------------------------------------------------------


def find_offers(ctx: Ctx, stage_name: str, limit: int) -> list[Offer]:
    """One search per gpu_name, merged and sorted by price."""
    stage = ctx.stage(stage_name)
    offers: list[Offer] = []
    for name in stage.gpu_names:
        offers += vastai.search_offers(stage_query(stage, name), limit, stage.disk_gb)
    return sorted(offers, key=lambda o: o.dph)[:limit]


# How many offers per gpu_name the recheck reads before giving up on finding the chosen one.
RECHECK_LIMIT = 200


def recheck_offer(stage: Stage, offer_id: int, max_dph: float) -> Offer:
    """The chosen offer, searched for exactly as `offers` lists it (one search per gpu_name)
    and picked out by id here: vast.ai's search answers [] to any query with an `id=` term."""
    found = {
        o.id: o
        for name in stage.gpu_names
        for o in vastai.search_offers(stage_query(stage, name), RECHECK_LIMIT, stage.disk_gb)
    }
    if offer_id not in found:
        raise VastgpuError(
            f"offer {offer_id} is gone: it is not among the {RECHECK_LIMIT} cheapest offers per "
            f"gpu_name that the stage's query lists now (rented, removed, or no longer matching)"
        )
    problems = offer_problems(stage, found[offer_id], max_dph)
    if problems:
        raise VastgpuError(f"offer {offer_id} does not fit: " + "; ".join(problems))
    return found[offer_id]


# up -------------------------------------------------------------------------


def up(
    ctx: Ctx, stage_name: str, offer_id: int, max_dph: float, max_hours: float | None, yes: bool
) -> InstanceState:
    stage = ctx.stage(stage_name)
    label = ctx.label(stage_name)
    hours = stage.max_hours if max_hours is None else max_hours
    if hours <= 0 or max_dph <= 0:
        raise VastgpuError("--max-hours and --max-dph must be positive")
    if hours > stage.max_hours:
        raise VastgpuError(
            f"--max-hours {hours:g} is above stage {stage.name}'s max_hours {stage.max_hours:g}"
        )
    existing = ctx.store.read_state(label)
    if existing is not None:
        raise VastgpuError(
            f"{label} already has instance {existing.instance_id} recorded in "
            f"{ctx.store.state_path(label)}; it may still be running (and billing). "
            f"Run `vastgpu --project {ctx.project_dir} down --stage {stage.name}` first."
        )

    offer = recheck_offer(stage, offer_id, max_dph)
    say(
        f"offer {offer.id}: {offer.num_gpus}x {offer.gpu_name}, ${offer.dph:.4f}/h "
        f"(priced with {stage.disk_gb} GB disk), CUDA {offer.cuda:g}, {offer.geolocation or '?'}"
    )
    say(
        f"cost estimate: ${offer.dph:.4f}/h x {hours:g} h = ${offer.dph * hours:.2f}, the most "
        f"this rental can cost before the watchdog destroys it (its clock starts when it "
        f"arms, a few minutes after create)"
    )
    if not yes:
        raise VastgpuError("refusing to rent without --yes: creating an instance is a purchase")

    ctx.store.ensure()
    onstart = ctx.store.tmp_dir / f"onstart-{label}.sh"
    onstart.write_text(watchdog.render(label, hours))
    say(f"creating instance from offer {offer_id} ({stage.image}, {stage.disk_gb} GB disk)")
    try:
        instance_id = vastai.create_instance(
            offer_id, stage.image, stage.disk_gb, label, str(onstart)
        )
    except VastaiError as e:
        if e.status_code is None:
            raise VastgpuError(
                f"{e}\nThe create may still have gone through: check `vastai show instances` "
                f"for label {label} and destroy it if it is there."
            ) from None
        raise
    state = InstanceState(
        project=ctx.config.project,
        stage=stage.name,
        label=label,
        project_dir=str(ctx.project_dir),
        instance_id=instance_id,
        offer_id=offer_id,
        started_at=ctx.clock.now(),
        max_dph=max_dph,
        max_hours=hours,
        image=stage.image,
        gpu_name=offer.gpu_name,
        num_gpus=offer.num_gpus,
        vm=stage.vm,
    )
    ctx.store.write_state(state)
    say(f"created instance {instance_id} ({label}); state: {ctx.store.state_path(label)}")
    try:
        return _bring_up(ctx, state)
    except BaseException as e:
        warn(f"up failed: {e or type(e).__name__}; destroying instance {instance_id}")
        latest = ctx.store.read_state(label) or state
        _destroy_and_close(ctx, latest, f"up failed: {e or type(e).__name__}")
        raise


def _record_price(ctx: Ctx, state: InstanceState, dph: float) -> InstanceState:
    state = state.model_copy(update={"dph": dph})
    ctx.store.write_state(state)
    ctx.store.append(
        UpRecord(
            label=state.label,
            project=state.project,
            stage=state.stage,
            project_dir=state.project_dir,
            instance_id=state.instance_id,
            offer_id=state.offer_id,
            dph=dph,
            started_at=state.started_at,
            max_hours=state.max_hours,
            max_dph=state.max_dph,
            image=state.image,
            gpu_name=state.gpu_name,
            num_gpus=state.num_gpus,
            vm=state.vm,
        )
    )
    return state


def _bring_up(ctx: Ctx, state: InstanceState) -> InstanceState:
    poll = ctx.settings.poll_seconds
    boot_timeout, arm_timeout = (
        (ctx.settings.vm_boot_timeout_s, ctx.settings.vm_arm_timeout_s)
        if state.vm
        else (ctx.settings.boot_timeout_s, ctx.settings.arm_timeout_s)
    )
    deadline = ctx.clock.monotonic() + boot_timeout
    while True:
        inst = vastai.show_instance(state.instance_id)
        if inst is None:
            raise VastgpuError(f"instance {state.instance_id} vanished while starting")
        if state.dph is None:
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
            raise VastgpuError(f"not running after {boot_timeout:.0f}s")
        say(f"waiting: status {inst.status}")
        ctx.clock.sleep(poll)

    say("running; waiting for SSH and the watchdog's armed line")
    probe = watchdog.armed_probe(state.max_hours)
    deadline = ctx.clock.monotonic() + arm_timeout
    last = "no answer yet"
    while True:
        try:
            if remote.ssh_quiet(ctx.ssh(state, probe), timeout=60) == 0:
                break
            last = "ssh ran but the armed line is not in the log yet"
        except VastaiError as e:
            last = str(e)
        if ctx.clock.monotonic() > deadline:
            raise VastgpuError(f"watchdog not armed after {arm_timeout:.0f}s ({last})")
        ctx.clock.sleep(poll)
    say(
        f"watchdog armed: instance {state.instance_id} destroys itself after "
        f"{state.max_hours:g} h. Next: push, run, pull, down."
    )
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


def _destroy_and_close(ctx: Ctx, state: InstanceState, reason: str) -> DownRecord | None:
    if state.dph is None:
        inst = vastai.show_instance(state.instance_id)
        if inst is not None:
            state = _record_price(ctx, state, inst.dph)
    # A 404 "Instance not found" means it is already gone.
    with contextlib.suppress(vastai.NotFound):
        vastai.destroy_instance(state.instance_id)
    _wait_gone(ctx, state.instance_id)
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


def down(ctx: Ctx, stage_name: str, reason: str = "down") -> DownRecord | None:
    state = ctx.require_state(ctx.label(stage_name))
    say(f"destroying instance {state.instance_id} ({state.label})")
    record = _destroy_and_close(ctx, state, reason)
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
            file = f"vastgpu-{name}-{sha[:12]}.tar.gz"
            local = Path(tmp) / file
            remote.archive(path, local)
            say(f"pushing {path} @ {sha[:12]} -> {remote_dir}")
            if state.vm:  # `vastai copy` refuses paths of a VM (storage.py:123-126)
                code, err = remote.scp(ctx.scp(state, str(local), f":/workspace/{file}"))
                if code != 0:
                    raise VastgpuError(f"scp of {file} to the VM failed ({code}): {err.strip()}")
            else:
                # Into /workspace, never / or /root (docs.vast.ai/cli/reference/copy).
                vastai.copy(f"local:{local}", f"C.{state.instance_id}:/workspace/{file}")
            q_dir, q_file = shlex.quote(remote_dir), shlex.quote(f"/workspace/{file}")
            unpack = f"mkdir -p {q_dir} && tar -xzf {q_file} -C {q_dir} && rm -f {q_file}"
            if remote.ssh_quiet([*ssh_base[:-1], unpack], timeout=600) != 0:
                raise VastgpuError(
                    f"unpacking {file} into {remote_dir} failed (did the copy land?)"
                )
    state = state.model_copy(
        update={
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


def run(ctx: Ctx, stage_name: str) -> int:
    stage = ctx.stage(stage_name)
    state = ctx.require_state(ctx.label(stage_name))
    if state.dph is None:
        raise VastgpuError(f"{state.label}: the instance price was never read back; run down")
    if state.git_commit is None:
        raise VastgpuError(f"nothing pushed to instance {state.instance_id}; run push first")
    missing = [r.name for r in ctx.config.extra_repos if r.name not in state.extra_commits]
    if missing:
        raise VastgpuError(f"extra repos {missing} were not pushed; run push again")
    env = run_env(ctx, stage, state, state.git_commit)
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    command = (
        f"export {exports} && cd {shlex.quote(ctx.config.remote_dir)} "
        f"&& ( {stage.setup} ) && ( {stage.run} )"
    )
    log = (
        ctx.store.logs_dir
        / f"{state.label}-{state.instance_id}-{ctx.clock.now():%Y%m%dT%H%M%SZ}.log"
    )
    say(f"running {stage.name} on instance {state.instance_id}; log: {log}")
    code = remote.ssh_stream(ctx.ssh(state, command), log)
    say(f"remote exit code {code}; log: {log}")
    return code


def pull(ctx: Ctx, stage_name: str) -> list[str]:
    """Copy each results path back; return the paths that came back missing or partial."""
    stage = ctx.stage(stage_name)
    state = ctx.require_state(ctx.label(stage_name))
    missing = []
    for path in stage.results:
        local = ctx.project_dir / path
        # rsync nests a source dir inside the destination unless the source ends in '/'
        # (docs.vast.ai/guides/instances/storage/data-movement), so copy into the parent:
        # this lands at <project>/<path> for files and directories alike.
        local.parent.mkdir(parents=True, exist_ok=True)
        if state.vm:  # scp -r also lands a directory inside the destination
            code, err = remote.scp(
                ctx.scp(state, f":{ctx.config.remote_dir}/{path}", str(local.parent))
            )
            failed = code != 0
        else:
            out = vastai.copy(
                f"C.{state.instance_id}:{ctx.config.remote_dir}/{path}", f"local:{local.parent}"
            )
            failed = "rsync error" in out.stderr or "No such file" in out.stderr
        if not local.exists() or failed:
            warn(f"warning: results path {path!r} did not come back (missing on the instance?)")
            missing.append(path)
        else:
            say(f"pulled {path} -> {local}")
    return missing


# run-all --------------------------------------------------------------------


def _raise_interrupted(signum: int, frame: FrameType | None) -> None:
    raise Interrupted(signal.Signals(signum).name)


def _hold_on(signum: int, frame: FrameType | None) -> None:
    warn(f"{signal.Signals(signum).name} ignored: still destroying the instance, please wait")


def _last_down(ctx: Ctx, label: str, since: datetime) -> DownRecord | None:
    downs = [
        r
        for r in ctx.store.records()
        if isinstance(r, DownRecord) and r.label == label and r.ended_at >= since
    ]
    return downs[-1] if downs else None


def run_all(
    ctx: Ctx, stage_name: str, offer_id: int, max_dph: float, max_hours: float | None, yes: bool
) -> int:
    """up -> push -> run -> pull -> down. down runs on every exit path.

    The exit code is run's, 130 on SIGINT/SIGTERM, or 1 if another step failed.
    """
    label = ctx.label(stage_name)
    began = ctx.clock.now()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        signal.signal(sig, _raise_interrupted)
    code = 1
    try:
        ran = interrupted = False
        try:
            up(ctx, stage_name, offer_id, max_dph, max_hours, yes)
            push(ctx, stage_name)
            ran = True
            code = run(ctx, stage_name)
        except Interrupted as e:
            warn(f"{e} received: cleaning up")
            code, interrupted = 130, True
        except VastgpuError as e:
            warn(f"error: {e}")
            code = 1
        if ran and not interrupted:  # pull even if run failed
            try:
                pull(ctx, stage_name)
            except Interrupted as e:
                warn(f"{e} received during pull: cleaning up")
                code = 130
            except VastgpuError as e:
                warn(f"error: pull failed: {e}")
                code = code or 1
    finally:
        for sig in signals:
            signal.signal(sig, _hold_on)
        try:
            code = _final_down(ctx, stage_name, label, code)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    record = _last_down(ctx, label, began)
    if record is not None:
        say(ledger_line(record))
    return code


def _final_down(ctx: Ctx, stage_name: str, label: str, code: int) -> int:
    for attempt in range(1, 4):
        if ctx.store.read_state(label) is None:
            return code
        try:
            down(ctx, stage_name, reason=f"run-all (exit {code})")
            return code
        except VastgpuError as e:
            warn(f"error: down attempt {attempt} failed: {e}")
            ctx.clock.sleep(ctx.settings.poll_seconds)
    warn(
        f"INSTANCE MAY STILL BE RUNNING AND BILLING: run "
        f"`vastgpu --project {ctx.project_dir} down --stage {stage_name}` now"
    )
    return code or 1
