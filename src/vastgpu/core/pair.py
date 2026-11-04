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
3. Pushes the code to both, then makes a throwaway ed25519 keypair for this run (never the
   owner's key), authorises its public key on the model box, and gives the private key, with
   the model box's host key as this Mac recorded it, to the runner only.
4. Runs the model's setup and run, which start its server and exit 0. Then the runner's
   setup, a tunnel from the runner's 127.0.0.1:<port> to the model box's 127.0.0.1:<port>
   (`ssh -N -L`, so the port is never public), the runner's run, and the tunnel closed. Both
   runs are detached on their boxes (remote_run), so they go on if this Mac stops.
5. Pulls both sides' results, destroys both on every exit path, and deletes the local key.

Each side's state file records how far it got, so `resume` (or run-all again) carries a pair
on after this Mac died: from booting, pushing, the key, either run, to pulling and down.

Both sides see VASTGPU_PAIR_* and VASTGPU_PEER_* variables: the partner's instance id, label,
GPU and real $/h, the pair's total $/h, and the earlier of the two watchdog deadlines.
"""

import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from vastgpu.core import remote, rental, vastai
from vastgpu.core.project import bandwidth_usd, get_pair
from vastgpu.core.rental import (
    Ctx,
    Interrupted,
    Plan,
    bring_up_or_diagnose,
    create,
    driving,
    final_down,
    guarded_signals,
    instance_gone,
    plan_up,
    pull_rest,
    push,
    report_costs,
    resumable,
    rewatch,
    run,
    run_code,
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


_INSTALL_SSH = (
    "command -v ssh >/dev/null || { export DEBIAN_FRONTEND=noninteractive; "
    "apt-get update -q && apt-get install -y -q --no-install-recommends openssh-client; }"
)


def _options(ssh_port: int) -> str:
    """The runner's ssh options to the model box: the throwaway key alone, and only the host
    key this Mac recorded."""
    return " ".join(
        [
            f"-i {_DIR}/id_ed25519",
            f"-p {ssh_port}",
            "-o BatchMode=yes",
            "-o IdentitiesOnly=yes",
            "-o StrictHostKeyChecking=yes",
            f"-o UserKnownHostsFile={_DIR}/known_hosts",
        ]
    )


def tunnel_commands(host: str, ssh_port: int, port: int) -> tuple[str, str]:
    """Shell for the runner: open the tunnel to the model box (installing an ssh client if the
    image has none), and close it. It trusts only the host key this Mac recorded."""
    options = " ".join(
        [
            _options(ssh_port),
            "-o ExitOnForwardFailure=yes",
            "-o ServerAliveInterval=30",
            "-o ServerAliveCountMax=4",
        ]
    )
    target = shlex.quote(f"root@{host}")
    install = _INSTALL_SSH
    up = (
        f"{install} && ssh -f -N -M -S {_DIR}/tunnel.ctl {options} "
        f"-L 127.0.0.1:{port}:127.0.0.1:{port} {target} && "
        f"echo 'vastgpu: tunnel up: 127.0.0.1:{port} -> the model box 127.0.0.1:{port}'"
    )
    down = f"ssh -S {_DIR}/tunnel.ctl -O exit {target} >/dev/null 2>&1 || true"
    return up, down


AUTH_OK, PAIR_OK = "vastgpu-pair-auth-ok", "vastgpu-pair-ok"
PREFLIGHT_TRIES = 12  # VASTGPU_POLL_SECONDS apart: vast.ai says a new key can take seconds


def preflight_command(host: str, ssh_port: int, port: int) -> str:
    """Shell for the runner, run right after both boxes are up: can it log in to the model box
    with the pair key, and may it forward a port there? (`ssh -W` to the model's port: with
    nothing listening yet, ssh says "connect failed"; a box that forbids forwarding says
    "administratively prohibited".) Prints one line: vastgpu-pair-ok, auth-failed: <ssh's
    last words> or forwarding-refused: <...>."""
    options = f"{_options(ssh_port)} -o ConnectTimeout=20"
    target = shlex.quote(f"root@{host}")
    return (
        f"{_INSTALL_SSH} >/dev/null 2>&1; "
        f"out=$(ssh {options} {target} echo {AUTH_OK} 2>&1 < /dev/null); "
        f'case "$out" in *{AUTH_OK}*) ;; '
        f'*) echo "auth-failed: $(printf %s "$out" | tail -n 2 | tr "\\n" " ")"; exit 0 ;; esac; '
        f"fwd=$(ssh {options} -W 127.0.0.1:{port} {target} 2>&1 >/dev/null < /dev/null); "
        f'case "$fwd" in *"administratively prohibited"*) '
        f'echo "forwarding-refused: $(printf %s "$fwd" | tail -n 1)"; exit 0 ;; esac; '
        f"echo {PAIR_OK}"
    )


def _model_diagnostics() -> str:
    """What the model box's sshd makes of keys, for a preflight that failed (no key contents)."""
    return (
        "echo '== ~ and ~/.ssh'; ls -ld ~ ~/.ssh ~/.ssh/authorized_keys 2>&1; "
        "echo '== pair keys in ~/.ssh/authorized_keys'; "
        "grep -c 'vastgpu-pair' ~/.ssh/authorized_keys 2>&1; "
        "echo '== sshd settings'; grep -hiE "
        "'^[[:space:]]*(AuthorizedKeys|StrictModes|AllowTcpForwarding|PubkeyAuthentication|"
        "PermitRootLogin)' /etc/ssh/sshd_config /etc/ssh/sshd_config.d/*.conf 2>&1; "
        "echo '== sshd'; ps -eo args 2>/dev/null | grep -E '[s]shd' | head -n 5"
    )


def preflight(ctx: Ctx, model: InstanceState, runner: InstanceState, port: int) -> None:
    """Before anything heavy runs on either box: the runner logs in to the model box with the
    pair key and may forward a port there. A refused login is retried (a key vast.ai attached
    can take seconds to reach the box); then, or at once for refused forwarding, the model
    box's ssh setup is saved to logs/ and this raises."""
    host, ssh_port = vastai.ssh_url(model.instance_id)
    command = preflight_command(host, ssh_port, port)
    last = "no answer"
    for attempt in range(1, PREFLIGHT_TRIES + 1):
        code, out, err = remote.ssh_capture(ctx.ssh(runner, command), timeout=180)
        lines = [line for line in out.splitlines() if line.strip()]
        answer = lines[-1].strip() if lines else ""
        if code == 0 and answer == PAIR_OK:
            say(
                f"pair preflight: the runner (instance {runner.instance_id}) logs in to the model "
                f"box (instance {model.instance_id}) with the pair key and may forward port {port}"
            )
            return
        last = answer or f"ssh to the runner exited {code}: {err.strip()[-200:] or 'no message'}"
        if answer.startswith("forwarding-refused"):
            break
        if attempt < PREFLIGHT_TRIES:
            ctx.clock.sleep(ctx.settings.poll_seconds)
    stamp = f"{ctx.clock.now():%Y%m%dT%H%M%SZ}"
    path = ctx.store.logs_dir / f"{model.label}-{model.instance_id}-pair-preflight-{stamp}.log"
    try:
        dcode, dout, derr = remote.ssh_capture(ctx.ssh(model, _model_diagnostics()), timeout=90)
        text = dout + (f"\n== ssh exit {dcode}\n{derr}" if dcode or derr.strip() else "")
    except VastgpuError as e:
        text = f"could not collect diagnostics: {e}"
    ctx.store.ensure()
    path.write_text(f"pair preflight failed: {last}\n\n{text}")
    for line in text.strip().splitlines()[-30:]:
        warn(f"  | {line}")
    raise VastgpuError(
        f"pair preflight: the runner (instance {runner.instance_id}) cannot use the model box "
        f"(instance {model.instance_id}, {host}:{ssh_port}) with the pair key: "
        f"{last.strip().rstrip('.')}. Nothing "
        f"heavy ran on either box. The model box's ssh setup: {path}"
    )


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
    model box's host keys. The private key travels on ssh's stdin, never a command line.

    The public key goes to the model box through vast.ai (`vastai attach ssh`), the way vast.ai
    lets a key into an instance. On 2026-11-04 a key appended to ~/.ssh/authorized_keys by
    hand was refused there (the runner's tunnel: "Permission denied (publickey)" after 12
    minutes of setup) while the keys vast.ai manages worked. It is still appended too, for an
    image whose sshd reads the file; the preflight checks that one of them works."""
    public = key.with_suffix(".pub").read_text().strip()
    vastai.attach_ssh(model.instance_id, public)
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
        f"pair key: attached to the model box (instance {model.instance_id}) through vast.ai, "
        f"private half on the runner (instance {runner.instance_id}) only"
    )


def _states(ctx: Ctx, s: Sides) -> tuple[InstanceState, InstanceState]:
    return (
        ctx.require_state(ctx.label(s.model.name)),
        ctx.require_state(ctx.label(s.runner.name)),
    )


def _create_both(ctx: Ctx, label: str, model_plan: Plan, runner_plan: Plan) -> None:
    """Create both before waiting for either, so they boot together. Anything raised leaves
    the states for the caller's finally to destroy both."""
    create(ctx, model_plan, pair=label)
    create(ctx, runner_plan, pair=label)


def drive(ctx: Ctx, s: Sides, label: str) -> int:
    """Carry both sides on from their recorded phases: bring each up, push both, give the
    runner the throwaway key, run (or re-attach to) the model side, then the runner inside its
    tunnel. The runner's exit code, or the model's when it failed."""
    for side in (s.model, s.runner):
        state = ctx.require_state(ctx.label(side.name))
        if state.phase == "created":
            bring_up_or_diagnose(ctx, state)
    model, runner = _states(ctx, s)
    if runner.phase in ("up", "pushed"):  # the runner's run has not started: check the link
        if not runner.pair_connected:
            ctx.store.ensure()
            folder = Path(tempfile.mkdtemp(prefix=f"pair-{label}-", dir=ctx.store.tmp_dir))
            try:  # the key leaves this Mac as soon as both boxes have their half
                _connect(ctx, model, runner, _keypair(ctx, folder, label))
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            runner = runner.model_copy(update={"pair_connected": True})
            ctx.store.write_state(runner)
        preflight(ctx, model, runner, s.stage.pair.port)
    for side in (s.model, s.runner):
        if ctx.require_state(ctx.label(side.name)).phase == "up":
            push(ctx, side.name)
    model, runner = _states(ctx, s)
    if model.phase in ("pushed", "running"):
        say(f"model side: setup and run on instance {model.instance_id}")
        run(ctx, s.model.name, extra_env=pair_env(s.stage, label, model, runner), attach=True)
    model, runner = _states(ctx, s)
    if run_code(model) != 0:
        warn(f"the model side exited {run_code(model)}, so the runner did not run")
        return run_code(model)
    if runner.phase in ("pushed", "running"):
        host, ssh_port = vastai.ssh_url(model.instance_id)
        say(f"runner side: setup, tunnel and run on instance {runner.instance_id}")
        run(
            ctx,
            s.runner.name,
            extra_env=pair_env(s.stage, label, runner, model),
            around=tunnel_commands(host, ssh_port, s.stage.pair.port),
            attach=True,
        )
    return run_code(ctx.store.read_state(runner.label))


def _labels(ctx: Ctx, s: Sides) -> list[str]:
    return [ctx.label(side.name) for side in (s.model, s.runner)]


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
    When either side has a rental recorded already, it resumes the pair instead.

    The exit code is the runner's (or the model's when it failed), 130 on SIGINT/SIGTERM, or 1
    if another step failed.
    """
    s = sides(ctx, stage_name)
    label = ctx.label(stage_name)
    with driving(ctx, _labels(ctx, s)):
        if any(ctx.store.read_state(x) for x in _labels(ctx, s)):
            say(f"{label} has a rental recorded already: resuming it, not renting another")
            return _resume(ctx, s, label)
        model_plan, runner_plan = plan_pair(
            ctx, s, model_max_dph, runner_max_dph, max_hours, max_cost
        )
        if not yes:
            raise VastgpuError("refusing to rent without --yes: creating instances is a purchase")
        began = ctx.clock.now()
        code = 1
        with guarded_signals() as hold:
            try:
                interrupted = False
                try:
                    _create_both(ctx, label, model_plan, runner_plan)
                    code = drive(ctx, s, label)
                except Interrupted as e:
                    warn(f"{e} received: cleaning up")
                    code, interrupted = 130, True
                except VastgpuError as e:
                    warn(f"error: {e}")
                    code = 1
                if not interrupted:  # pull both, even after a failed run
                    code = pull_rest(ctx, [s.runner.name, s.model.name], code)
            finally:
                hold()
                for side in (s.runner, s.model):
                    code = final_down(ctx, side.name, ctx.label(side.name), code)
        return _report(ctx, s, label, began, code)


def resume(ctx: Ctx, stage_name: str) -> int:
    """Carry on a pair whose vastgpu stopped, as run-all would have. If either box is gone, no
    new run starts: a run still going on the other is waited for and pulled, then both are
    closed."""
    s = sides(ctx, stage_name)
    with driving(ctx, _labels(ctx, s)):
        return _resume(ctx, s, ctx.label(stage_name))


def _resume(ctx: Ctx, s: Sides, label: str) -> int:
    recorded = {
        side.name: st
        for side in (s.model, s.runner)
        if (st := ctx.store.read_state(ctx.label(side.name)))
    }
    if not recorded:
        raise VastgpuError(f"no instance recorded for either side of {label}")
    for state in recorded.values():
        resumable(ctx, state)
        say(f"resuming {state.label}: instance {state.instance_id}, phase {state.phase}")
    began = ctx.clock.now()
    code = 1
    with guarded_signals() as hold:
        try:
            interrupted = False
            alive: list[str] = []
            try:
                alive = [name for name, st in recorded.items() if not instance_gone(ctx, st)]
                if len(alive) == 2:
                    for name in alive:
                        rewatch(ctx, recorded[name])
                    code = drive(ctx, s, label)
                else:
                    warn(
                        f"{label}: "
                        + ", ".join(
                            f"{recorded[n].label} (instance {recorded[n].instance_id}) is gone"
                            for n in recorded
                            if n not in alive
                        )
                        + "; no new run starts"
                    )
                    for name in alive:  # a run still going on the other box is waited for
                        if ctx.require_state(ctx.label(name)).phase == "running":
                            run(ctx, name, attach=True)
                    code = run_code(ctx.store.read_state(ctx.label(s.runner.name)))
            except Interrupted as e:
                warn(f"{e} received: cleaning up")
                code, interrupted = 130, True
            except VastgpuError as e:
                warn(f"error: {e}")
                code = 1
            if not interrupted:
                code = pull_rest(
                    ctx, [n for n in (s.runner.name, s.model.name) if n in alive], code
                )
        finally:
            hold()
            for side in (s.runner, s.model):
                code = final_down(ctx, side.name, ctx.label(side.name), code, reason="resume")
    return _report(ctx, s, label, began, code)


def _report(ctx: Ctx, s: Sides, label: str, began: datetime, code: int) -> int:
    downs = report_costs(ctx, _labels(ctx, s), began, wait=code != 130)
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
