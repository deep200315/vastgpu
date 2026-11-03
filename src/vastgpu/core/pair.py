"""Paired stages: two vast.ai instances rented as one, a model box that serves on its own
loopback and a runner that reaches it through an ssh tunnel (several cheap GPUs instead of one
expensive one).

run-all on a paired stage:

1. Plans both sides, each the cheapest fitting offer under its own --max-dph, and refuses
   before renting anything when the two ceilings (max-dph x max-hours each) add up to more
   than --max-cost.
2. Creates both before waiting for either, so they boot together, then waits for each to run
   and arm its own watchdog (a side with `watchdog = "mac"` starts its Mac watchdog at create
   and waits only for SSH). If either fails, both are destroyed.
3. Makes a throwaway ed25519 keypair for this run (never the owner's key), authorises its
   public key on the model box, and gives the private key, with the model box's host key as
   this Mac recorded it, to the runner only.
4. Pushes the code to both and runs the model's setup and run, which start its server and
   exit 0. Then the runner's setup, a tunnel from the runner's 127.0.0.1:<port> to the model
   box's 127.0.0.1:<port> (`ssh -N -L`, so the port is never public), the runner's run, and
   the tunnel closed.
5. Pulls both sides' results, destroys both on every exit path, and deletes the local key.

Both sides see VASTGPU_PAIR_* and VASTGPU_PEER_* variables: the partner's instance id, label,
GPU and real $/h, the pair's total $/h, and the earlier of the two watchdog deadlines.
"""

import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vastgpu.core import remote, rental, vastai
from vastgpu.core.project import bandwidth_usd, get_pair
from vastgpu.core.rental import (
    ArmError,
    Ctx,
    Interrupted,
    Plan,
    bring_up,
    create,
    final_down,
    guarded_signals,
    plan_up,
    pull_after_run,
    push,
    report_costs,
    run,
    save_diagnostics,
    say,
    utc,
    warn,
)
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.project import PairStage, Stage
from vastgpu.schemas.records import CostRecord, DownRecord, InstanceState

# On the runner (and the model box, for authorized_keys), under the ssh user's home.
REMOTE_DIR = "$HOME/.vastgpu-pair"
_DIR = '"$HOME/.vastgpu-pair"'  # quoted for the remote shell


@dataclass(frozen=True)
class Sides:
    stage: PairStage
    model: Stage
    runner: Stage


def sides(ctx: Ctx, name: str) -> Sides:
    return Sides(*get_pair(ctx.config, name))


def tunnel_commands(host: str, ssh_port: int, port: int) -> tuple[str, str]:
    """Shell for the runner: open the tunnel to the model box (installing an ssh client if the
    image has none), and close it. It trusts only the host key this Mac recorded."""
    options = " ".join(
        [
            f"-i {_DIR}/id_ed25519",
            f"-p {ssh_port}",
            "-o BatchMode=yes",
            "-o IdentitiesOnly=yes",
            "-o StrictHostKeyChecking=yes",
            f"-o UserKnownHostsFile={_DIR}/known_hosts",
            "-o ExitOnForwardFailure=yes",
            "-o ServerAliveInterval=30",
            "-o ServerAliveCountMax=4",
        ]
    )
    target = shlex.quote(f"root@{host}")
    install = (
        "command -v ssh >/dev/null || { export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update -q && apt-get install -y -q --no-install-recommends openssh-client; }"
    )
    up = (
        f"{install} && ssh -f -N -M -S {_DIR}/tunnel.ctl {options} "
        f"-L 127.0.0.1:{port}:127.0.0.1:{port} {target} && "
        f"echo 'vastgpu: tunnel up: 127.0.0.1:{port} -> the model box 127.0.0.1:{port}'"
    )
    down = f"ssh -S {_DIR}/tunnel.ctl -O exit {target} >/dev/null 2>&1 || true"
    return up, down


def pair_env(pair: PairStage, label: str, me: InstanceState, peer: InstanceState) -> dict[str, str]:
    """What one side sees of the pair: its role, the partner, the total $/h and the earlier
    of the two watchdog deadlines (empty when either is unknown)."""
    assert me.dph is not None
    assert peer.dph is not None
    deadlines = [d for d in (me.deadline_utc, peer.deadline_utc) if d is not None]
    return {
        "VASTGPU_PAIR": label,
        "VASTGPU_PAIR_ROLE": "model" if me.stage == pair.pair.model else "runner",
        "VASTGPU_PAIR_PORT": str(pair.pair.port),
        "VASTGPU_PAIR_DPH": str(me.dph + peer.dph),
        "VASTGPU_PAIR_DEADLINE_UTC": utc(min(deadlines)) if len(deadlines) == 2 else "",
        "VASTGPU_PEER_INSTANCE_ID": str(peer.instance_id),
        "VASTGPU_PEER_LABEL": peer.label,
        "VASTGPU_PEER_DPH": str(peer.dph),
        "VASTGPU_PEER_GPU_NAME": peer.gpu_name or "",
        "VASTGPU_PEER_DEADLINE_UTC": utc(peer.deadline_utc),
    }


def plan_pair(
    ctx: Ctx,
    s: Sides,
    model_max_dph: float,
    runner_max_dph: float,
    max_hours: float | None,
    max_cost: float,
) -> tuple[Plan, Plan]:
    """Both sides' cheapest offers, and the combined cap: nothing is created here."""
    if max_cost <= 0:
        raise VastgpuError("--max-cost must be positive")
    say(f"model side ({s.model.name}):")
    model = plan_up(ctx, s.model.name, None, model_max_dph, max_hours, cheapest=True)
    say(f"runner side ({s.runner.name}):")
    runner = plan_up(ctx, s.runner.name, None, runner_max_dph, max_hours, cheapest=True)
    ceilings = [p.max_dph * p.hours for p in (model, runner)]
    # Bandwidth comes on top of dph; priced at the chosen offers' rates for the traffic each
    # stage expects (an estimate: no watchdog bounds it).
    traffic = sum(
        bandwidth_usd(p.stage, offer) for p in (model, runner) if (offer := p.candidates[0][1])
    )
    total = sum(ceilings) + traffic
    say(
        f"pair cost ceiling: ${ceilings[0]:.2f} (model, ${model.max_dph:.4f}/h x "
        f"{model.hours:g} h) + ${ceilings[1]:.2f} (runner, ${runner.max_dph:.4f}/h x "
        f"{runner.hours:g} h) + about ${traffic:.2f} expected bandwidth = ${total:.2f}, "
        f"--max-cost ${max_cost:.2f}"
    )
    if total > max_cost + 1e-9:
        raise VastgpuError(
            f"the pair could cost up to ${total:.2f}, above --max-cost ${max_cost:.2f}: lower "
            f"a --*-max-dph or --max-hours, or raise --max-cost"
        )
    return model, runner


def _keypair(ctx: Ctx, folder: Path, label: str) -> Path:
    """A fresh ed25519 keypair in folder (private, made by mkdtemp); the private key's path."""
    key = folder / "id_ed25519"
    stamp = f"{ctx.clock.now():%Y%m%dT%H%M%SZ}"
    try:
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"vastgpu-pair {label} {stamp}",
             "-f", str(key)],
            check=True, capture_output=True, timeout=60,
        )  # fmt: skip
    except FileNotFoundError:
        raise VastgpuError("ssh-keygen is not on PATH") from None
    except subprocess.CalledProcessError as e:
        raise VastgpuError(f"ssh-keygen failed: {e.stderr.decode(errors='replace')}") from None
    return key


def _model_host_keys(ctx: Ctx, model: InstanceState) -> bytes:
    """The model box's host key lines, as this Mac's ssh recorded them on first contact."""
    path = ctx.known_hosts(model.instance_id)
    data = path.read_bytes() if path.is_file() else b""
    if not data.strip():
        raise VastgpuError(
            f"no host key recorded for the model box (instance {model.instance_id}) in {path}"
        )
    return data


def _connect(ctx: Ctx, model: InstanceState, runner: InstanceState, key: Path) -> None:
    """Authorise the throwaway key on the model box; give the runner the private key and the
    model box's host keys. The private key travels on ssh's stdin, never a command line."""
    public = key.with_suffix(".pub").read_text().strip()
    append = (
        f"umask 077 && mkdir -p ~/.ssh && printf '%s\\n' {shlex.quote(public)} "
        ">> ~/.ssh/authorized_keys"
    )
    code, _, err = remote.ssh_capture(ctx.ssh(model, append), timeout=120)
    if code != 0:
        raise VastgpuError(
            f"authorising the pair key on the model box failed: ssh exited {code}: "
            f"{err.strip()[-300:] or 'no message'}"
        )
    base = ctx.ssh(runner, "true")
    remote.ssh_write(base, key.read_bytes(), f"{REMOTE_DIR}/id_ed25519")
    remote.ssh_write(base, _model_host_keys(ctx, model), f"{REMOTE_DIR}/known_hosts")
    say(
        f"pair key: authorised on the model box (instance {model.instance_id}), private half "
        f"on the runner (instance {runner.instance_id}) only"
    )


def _states(ctx: Ctx, s: Sides) -> tuple[InstanceState, InstanceState]:
    return (
        ctx.require_state(ctx.label(s.model.name)),
        ctx.require_state(ctx.label(s.runner.name)),
    )


def _rent_both(
    ctx: Ctx, label: str, model_plan: Plan, runner_plan: Plan
) -> tuple[InstanceState, InstanceState]:
    """Create both, then bring each up. Anything raised leaves the states for the caller's
    finally to destroy both."""
    created = [create(ctx, model_plan, pair=label)]
    created.append(create(ctx, runner_plan, pair=label))
    ready = []
    for state, verify_gpu in created:
        try:
            ready.append(bring_up(ctx, state, verify_gpu=verify_gpu))
        except ArmError as e:
            save_diagnostics(ctx, ctx.store.read_state(state.label) or state, str(e))
            raise
    return ready[0], ready[1]


def _run_both(ctx: Ctx, s: Sides, label: str) -> int:
    """Push, connect, run the model then the runner; the runner's exit code."""
    push(ctx, s.model.name)
    push(ctx, s.runner.name)
    model, runner = _states(ctx, s)
    ctx.store.ensure()
    folder = Path(tempfile.mkdtemp(prefix=f"pair-{label}-", dir=ctx.store.tmp_dir))
    try:  # the key leaves this Mac as soon as both boxes have their half
        _connect(ctx, model, runner, _keypair(ctx, folder, label))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    say(f"model side: setup and run on instance {model.instance_id}")
    code = run(ctx, s.model.name, extra_env=pair_env(s.stage, label, model, runner))
    if code != 0:
        warn(f"the model side exited {code}, so the runner did not run")
        return code
    host, ssh_port = vastai.ssh_url(model.instance_id)
    say(f"runner side: setup, tunnel and run on instance {runner.instance_id}")
    return run(
        ctx,
        s.runner.name,
        extra_env=pair_env(s.stage, label, runner, model),
        around=tunnel_commands(host, ssh_port, s.stage.pair.port),
    )


def run_all(
    ctx: Ctx,
    stage_name: str,
    model_max_dph: float,
    runner_max_dph: float,
    max_cost: float,
    max_hours: float | None,
    yes: bool,
) -> int:
    """Rent both sides, run model then runner, pull both, and destroy both on every exit path.

    The exit code is the runner's (or the model's when it failed), 130 on SIGINT/SIGTERM, or 1
    if another step failed.
    """
    s = sides(ctx, stage_name)
    label = ctx.label(stage_name)
    model_plan, runner_plan = plan_pair(ctx, s, model_max_dph, runner_max_dph, max_hours, max_cost)
    if not yes:
        raise VastgpuError("refusing to rent without --yes: creating instances is a purchase")
    began = ctx.clock.now()
    code = 1
    with guarded_signals() as hold:
        try:
            rented = interrupted = False
            try:
                _rent_both(ctx, label, model_plan, runner_plan)
                rented = True
                code = _run_both(ctx, s, label)
            except Interrupted as e:
                warn(f"{e} received: cleaning up")
                code, interrupted = 130, True
            except VastgpuError as e:
                warn(f"error: {e}")
                code = 1
            if rented and not interrupted:  # pull both, even after a failed run
                code = pull_after_run(ctx, s.runner.name, code)
                code = pull_after_run(ctx, s.model.name, code)
        finally:
            hold()
            for side in (s.runner, s.model):
                code = final_down(ctx, side.name, ctx.label(side.name), code)
    labels = [ctx.label(side.name) for side in (s.model, s.runner)]
    downs = report_costs(ctx, labels, began, wait=code != 130)
    at_dph = sum(d.cost for d in downs)
    say(f"pair {label}: ${at_dph:.2f} at dph; billed: {_billed_total(ctx, downs)}")
    return code


def _billed_total(ctx: Ctx, downs: list[DownRecord]) -> str:
    try:
        records = ctx.store.records()
    except VastgpuError:
        return "unknown"
    billed = {r.instance_id: r.billed for r in records if isinstance(r, CostRecord)}
    if not downs or any(d.instance_id not in billed for d in downs):
        return "not all in the invoices yet (`vastgpu ledger --reconcile` later)"
    return f"${sum(billed[d.instance_id].total_usd for d in downs):.2f}"


def down(ctx: Ctx, stage_name: str) -> None:
    """Destroy whichever sides of the pair are still recorded, each even if the other fails."""
    s = sides(ctx, stage_name)
    recorded = [x for x in (s.runner, s.model) if ctx.store.read_state(ctx.label(x.name))]
    if not recorded:
        raise VastgpuError(f"no instance recorded for either side of {ctx.label(stage_name)}")
    errors = []
    for side in recorded:
        try:
            rental.down(ctx, side.name)
        except VastgpuError as e:
            errors.append(f"{side.name}: {e}")
    if errors:
        raise VastgpuError("; ".join(errors))
