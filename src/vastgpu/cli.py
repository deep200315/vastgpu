"""`vastgpu --project <dir> <command>`: thin Typer layer over vastgpu.core."""

import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from vastgpu.config import Settings
from vastgpu.core import (
    billing,
    kaggle,
    kaggle_run,
    pair,
    rental,
    sweep_agent,
    vastai,
    watchdog,
)
from vastgpu.core import sweep as sweeping
from vastgpu.core.clock import Clock, SystemClock
from vastgpu.core.mac_watchdog import ProcessWatcher, Watcher
from vastgpu.core.project import (
    CONFIG_PATH,
    SEARCH_CUDA_FLOOR,
    estimate_usd,
    get_any_stage,
    load_project,
)
from vastgpu.core.rental import Ctx
from vastgpu.core.store import Store, summarize
from vastgpu.core.vastai import VastaiError, VastgpuError
from vastgpu.schemas.project import KaggleStage, PairStage, Stage

# The one clock every command uses; tests replace it with a fake one.
CLOCK: Clock = SystemClock()
# What starts and stops Mac watchdogs (watchdog = "mac"); tests replace it with a fake one.
WATCHER: Watcher = ProcessWatcher()

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Rent GPUs on vast.ai, or run on Kaggle's free GPUs, through their official CLIs.",
)

StageOpt = Annotated[str, typer.Option("--stage", help="Stage name from gpu/vastai.toml.")]
OfferOpt = Annotated[int, typer.Option("--offer", help="Offer id from `vastgpu offers`.")]
MaxDphOpt = Annotated[float, typer.Option("--max-dph", help="Most $/hour you accept.")]
VastOfferOpt = Annotated[
    int | None, typer.Option("--offer", help="vast.ai stages: offer id from `vastgpu offers`.")
]
VastMaxDphOpt = Annotated[
    float | None, typer.Option("--max-dph", help="vast.ai stages: most $/hour you accept.")
]
MaxHoursOpt = Annotated[
    float | None,
    typer.Option("--max-hours", help="Watchdog deadline; defaults to the stage's max_hours."),
]
YesOpt = Annotated[bool, typer.Option("--yes", help="Confirm the purchase.")]
CheapestOpt = Annotated[
    bool,
    typer.Option(
        "--cheapest", help="Rent the cheapest offer that fits the stage and --max-dph right now."
    ),
]
UploadYesOpt = Annotated[
    bool, typer.Option("--yes", help="Kaggle stages: confirm uploading code and starting a run.")
]


def _is_kaggle(c: Ctx, stage: str) -> bool:
    return isinstance(_guard(lambda: get_any_stage(c.config, stage)), KaggleStage)


def fail(msg: str) -> NoReturn:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


@app.callback()
def main_callback(
    ctx: typer.Context,
    project: Annotated[
        Path, typer.Option("--project", help="Project dir holding gpu/vastai.toml.")
    ] = Path("."),
) -> None:
    ctx.obj = project.resolve()


def _ctx(ctx: typer.Context) -> Ctx:
    project_dir: Path = ctx.obj
    settings = Settings()
    try:
        config = load_project(project_dir)
    except VastgpuError as e:
        fail(str(e))
    return Ctx(project_dir, config, settings, Store(settings.home), CLOCK, WATCHER)


def _stages_or_none(ctx: typer.Context) -> list[object]:
    try:
        return list(load_project(ctx.obj).stages)
    except VastgpuError:
        return []  # check reports the broken file below


def _guard[T](fn: Callable[[], T]) -> T:
    try:
        return fn()
    except VastgpuError as e:
        fail(str(e))


def _sweep(quiet: bool, report_live: bool = True) -> sweeping.Report:
    settings = Settings()
    return sweeping.sweep(
        Store(settings.home),
        settings,
        CLOCK,
        sweeping.VastaiClient(),
        WATCHER,
        quiet=quiet,
        report_live=report_live,
    )


def _sweep_first() -> None:
    """`up` and `run-all` first destroy every rental past its deadline: a Mac watchdog dies
    when the Mac restarts. Its problems are warnings; the new rental goes ahead."""
    try:
        report = _sweep(quiet=True, report_live=False)
    except VastgpuError as e:
        typer.echo(f"warning: the sweep failed: {e}; run `vastgpu sweep`", err=True)
        return
    if not report.ok:
        typer.echo(
            "warning: the sweep left a rental past its deadline that may still bill (above); "
            "run `vastgpu sweep` again",
            err=True,
        )


@app.command()
def check(
    ctx: typer.Context,
    online: Annotated[
        bool, typer.Option("--online", help="Also confirm the key with a read-only call.")
    ] = False,
) -> None:
    """Check vastai, the API key (exists, never read), ssh, rsync and vastai.toml."""
    ok = True

    def line(good: bool, text: str) -> None:
        nonlocal ok
        ok = ok and good
        typer.echo(f"{'ok  ' if good else 'FAIL'}  {text}")

    try:
        version = vastai.version()
        note = (
            ""
            if version == vastai.CONFIRMED_VERSION
            else (
                f" (vastgpu was checked against {vastai.CONFIRMED_VERSION}; parsers refuse "
                "unknown output)"
            )
        )
        line(True, f"vastai {version} at {shutil.which('vastai')}{note}")
    except VastaiError as e:
        line(False, str(e))

    # Where vastai looks for the key: VAST_API_KEY, else $XDG_CONFIG_HOME/vastai/vast_api_key
    # (vastai 1.10.0 cli/main.py:154 and cli/util.py:177). Existence only; never read.
    key_file = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    key_file = key_file / "vastai" / "vast_api_key"
    if os.environ.get("VAST_API_KEY"):
        line(True, "API key configured (VAST_API_KEY is set)")
    elif key_file.is_file():
        line(True, f"API key configured ({key_file} exists)")
    else:
        line(False, "no API key: run `vastai set api-key <key>` in your own terminal")

    if online:
        try:
            vastai.list_instances()
            line(True, "key accepted")
        except VastaiError as e:
            # Only the error class, never the message: it could echo account details.
            line(
                False,
                f"key check failed: HTTP {e.status_code}"
                if e.status_code
                else "key check failed: unexpected output from vastai show instances",
            )

    vast_stages = [st for st in _stages_or_none(ctx) if isinstance(st, Stage)]
    for st in vast_stages:
        typer.echo(
            f"      stage {st.name}: watchdog "
            + (
                "on this Mac (the instance is protected only while this Mac is on and online)"
                if st.watchdog == "mac"
                else "inside the instance (onstart)"
            )
        )
    need_key = [st.name for st in vast_stages if st.vm and st.watchdog == "instance"]
    if need_key:
        store = Store(Settings().home)
        which = f"watchdog key for VM stages {', '.join(need_key)}"
        try:
            watchdog.read_key(store.watchdog_key_path)
            line(True, f"{which}: {store.watchdog_key_path} (mode 600)")
        except VastgpuError as e:
            line(False, f"{which}: {e}")
    if any(st.watchdog == "mac" for st in vast_stages):
        found = shutil.which("caffeinate")
        line(
            found is not None or sys.platform != "darwin",
            f"caffeinate at {found} (keeps this Mac from idle sleep while a Mac watchdog waits)"
            if found
            else "no caffeinate: nothing keeps this machine awake while a Mac watchdog waits",
        )

    for tool, why in (("ssh", "push, run and pull: tar streams over it"),):
        found = shutil.which(tool)
        line(found is not None, f"{tool} {'at ' + found if found else 'not on PATH'} ({why})")

    project_dir: Path = ctx.obj
    try:
        config = load_project(project_dir)
        stages = ", ".join(f"{s.name} ({s.backend})" for s in config.stages)
        line(True, f"{project_dir / CONFIG_PATH}: project {config.project}, stages {stages}")
        if any(isinstance(s, KaggleStage) for s in config.stages):
            try:
                found = kaggle.version()
                note = (
                    ""
                    if found == kaggle.CONFIRMED_VERSION
                    else f" (vastgpu was checked against {kaggle.CONFIRMED_VERSION})"
                )
                line(True, f"kaggle {found} at {shutil.which('kaggle')}{note}")
            except VastgpuError as e:
                line(False, str(e))
            user = Settings().kaggle_user
            line(
                user is not None,
                f"Kaggle user {user}"
                if user
                else "VASTGPU_KAGGLE_USER is not set (your Kaggle username)",
            )
    except VastgpuError as e:
        line(False, str(e))
    if not ok:
        raise typer.Exit(1)


@app.command()
def offers(
    ctx: typer.Context,
    stage: StageOpt,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 10,
) -> None:
    """Search offers that fit a stage, cheapest first (each side's, for a paired stage)."""
    c = _ctx(ctx)
    if _is_pair(c, stage):
        s = _guard(lambda: pair.sides(c, stage))
        for role, side in (("model", s.model), ("runner", s.runner)):
            typer.echo(f"== {role} side: stage {side.name}")
            _print_offers(c, side.name, limit)
        return
    _print_offers(c, stage, limit)


def _print_offers(c: Ctx, stage: str, limit: int) -> None:
    found = _guard(lambda: rental.find_offers(c, stage, limit))
    if not found:
        typer.echo("no offers match this stage right now")
        return
    chosen = c.stage(stage)
    header = (
        f"{'id':>10}  {'gpu':<16} {'n':>2}  {'$/h':>8}  {'rel':>6}  {'CUDA':>5}  {'VM':>3}  "
        f"{'$/GB dn':>8}  {'$/GB up':>8}  {'est. $':>7}"
    )
    typer.echo(f"{header}  location")
    for o in found:
        rel = f"{o.reliability:.4f}" if o.reliability is not None else "?"
        vm = {True: "yes", False: "no", None: "?"}[o.vms_enabled]
        down = "?" if o.inet_down_cost is None else f"{o.inet_down_cost:.4f}"
        upload = "?" if o.inet_up_cost is None else f"{o.inet_up_cost:.4f}"
        estimate = estimate_usd(chosen, o, chosen.max_hours)
        typer.echo(
            f"{o.id:>10}  {o.gpu_name:<16} {o.num_gpus:>2}  {o.dph:>8.4f}  {rel:>6}  "
            f"{o.cuda:>5g}  {vm:>3}  {down:>8}  {upload:>8}  {estimate:>7.2f}  "
            f"{o.geolocation or '?'}"
        )
    typer.echo(
        f"($/h is dph_total priced with the stage's {chosen.disk_gb} GB disk; bandwidth is "
        f"billed per GB on top. est. $ is {chosen.max_hours:g} h at $/h plus the stage's "
        f"expected {chosen.expected_download_gb:g} GB down and {chosen.expected_upload_gb:g} GB "
        f"up; offers are sorted by it, as --cheapest picks)"
    )
    if chosen.vm is True:
        typer.echo("(vm stage: only machines with vms_enabled=true; VMs boot more slowly)")
    elif chosen.vm is False:
        typer.echo("(vm = false: only machines with vms_enabled=false)")
    if chosen.min_cuda < SEARCH_CUDA_FLOOR:
        typer.echo(
            f"(min_cuda {chosen.min_cuda:g} is below {SEARCH_CUDA_FLOOR:g}: vast.ai's search "
            "returns nothing for such a cuda_vers term, so CUDA is checked here instead)"
        )


@app.command()
def up(
    ctx: typer.Context,
    stage: StageOpt,
    max_dph: MaxDphOpt,
    offer: VastOfferOpt = None,
    cheapest: CheapestOpt = False,
    max_hours: MaxHoursOpt = None,
    yes: YesOpt = False,
) -> None:
    """Rent one instance for a stage (a purchase: needs --yes): --offer ID, or --cheapest.
    Sweeps first."""
    _sweep_first()
    c = _ctx(ctx)
    _guard(lambda: rental.up(c, stage, offer, max_dph, max_hours, yes, cheapest))


@app.command()
def push(ctx: typer.Context, stage: StageOpt, yes: UploadYesOpt = False) -> None:
    """Ship committed code (git archive HEAD) of the project and its extra repos. On Kaggle:
    upload it as a private dataset and start the stage's private kernel (needs --yes)."""
    c = _ctx(ctx)
    if _is_kaggle(c, stage):
        _guard(lambda: kaggle_run.push(c, stage, yes))
    else:
        _guard(lambda: rental.push(c, stage))


@app.command()
def status(ctx: typer.Context, stage: StageOpt) -> None:
    """Kaggle stages: the pushed kernel's status (QUEUED, RUNNING, COMPLETE, ERROR, ...)."""
    c = _ctx(ctx)
    if not _is_kaggle(c, stage):
        fail("status is for Kaggle stages; for vast.ai see `vastgpu ledger`")
    now = _guard(lambda: kaggle_run.status(c, stage))
    typer.echo(now.status + (f" ({now.failure})" if now.failure else ""))


@app.command()
def run(ctx: typer.Context, stage: StageOpt) -> None:
    """Run setup and run on the instance, detached (it goes on if this Mac stops), and wait
    for it; exits with the remote exit code."""
    c = _ctx(ctx)
    raise typer.Exit(_guard(lambda: rental.run(c, stage)))


@app.command()
def resume(ctx: typer.Context, stage: StageOpt) -> None:
    """Carry on a rental whose vastgpu stopped (a power cut, a closed terminal): finish
    booting and arming, push, run or re-attach to its detached run, pull and down. Closes a
    rental whose instance is gone. Sweeps first; run-all on a stage with a rental recorded
    does the same."""
    _sweep_first()
    c = _ctx(ctx)
    if _is_pair(c, stage):
        raise typer.Exit(_guard(lambda: pair.resume(c, stage)))
    raise typer.Exit(_guard(lambda: rental.resume(c, stage)))


@app.command()
def pull(ctx: typer.Context, stage: StageOpt) -> None:
    """Copy the stage's results paths back into the project. On Kaggle: download the finished
    kernel's output, record it in the ledger and run the stage's after_pull."""
    c = _ctx(ctx)
    if _is_kaggle(c, stage):
        raise typer.Exit(_guard(lambda: kaggle_run.pull(c, stage)))
    _guard(lambda: rental.pull(c, stage))


@app.command()
def down(ctx: typer.Context, stage: StageOpt) -> None:
    """Destroy the stage's instance and close its ledger entry (both, for a paired stage)."""
    c = _ctx(ctx)
    if _is_pair(c, stage):
        _guard(lambda: pair.down(c, stage))
    else:
        _guard(lambda: rental.down(c, stage))


PairDphOpt = Annotated[float | None, typer.Option(help="Paired stages: most $/hour for this side.")]
MaxCostOpt = Annotated[
    float | None,
    typer.Option(
        "--max-cost",
        help="Paired stages: refuse if both sides' max-dph x max-hours add up to more.",
    ),
]


def _is_pair(c: Ctx, stage: str) -> bool:
    return isinstance(_guard(lambda: get_any_stage(c.config, stage)), PairStage)


@app.command("run-all")
def run_all(
    ctx: typer.Context,
    stage: StageOpt,
    offer: VastOfferOpt = None,
    cheapest: CheapestOpt = False,
    max_dph: VastMaxDphOpt = None,
    max_hours: MaxHoursOpt = None,
    model_max_dph: PairDphOpt = None,
    runner_max_dph: PairDphOpt = None,
    max_cost: MaxCostOpt = None,
    yes: YesOpt = False,
) -> None:
    """vast.ai: up, push, run, pull, then down on every exit path (needs --max-dph, and --offer
    or --cheapest). Paired: both sides, each the cheapest under its own max-dph, within
    --max-cost. Kaggle: push, wait for the kernel, pull. Sweeps first."""
    _sweep_first()
    c = _ctx(ctx)
    pair_opts = (model_max_dph, runner_max_dph, max_cost)
    if _is_pair(c, stage):
        if offer is not None or max_dph is not None:
            fail("a paired stage takes --model-max-dph and --runner-max-dph, not --offer/--max-dph")
        if not cheapest or None in pair_opts:
            fail("a paired stage needs --cheapest, --model-max-dph, --runner-max-dph, --max-cost")
        assert model_max_dph is not None
        assert runner_max_dph is not None
        assert max_cost is not None
        raise typer.Exit(
            _guard(
                lambda: pair.run_all(
                    c, stage, model_max_dph, runner_max_dph, max_cost, max_hours, yes
                )
            )
        )
    if any(o is not None for o in pair_opts):
        fail("--model-max-dph, --runner-max-dph and --max-cost are for paired stages")
    if _is_kaggle(c, stage):
        if offer is not None or cheapest or max_dph is not None or max_hours is not None:
            fail("--offer, --cheapest, --max-dph and --max-hours are for vast.ai stages")
        raise typer.Exit(_guard(lambda: kaggle_run.run_all(c, stage, yes)))
    if max_dph is None:
        fail("a vast.ai stage needs --max-dph, and --offer or --cheapest")
    raise typer.Exit(
        _guard(lambda: rental.run_all(c, stage, offer, max_dph, max_hours, yes, cheapest))
    )


@app.command()
def sweep(
    quiet: Annotated[
        bool, typer.Option("--quiet", help="Say nothing when nothing is due (the agent).")
    ] = False,
) -> None:
    """Destroy every recorded rental past its deadline, of any project (a Mac watchdog dies
    when the Mac restarts), and close it in the ledger. Exit 1 if one is not confirmed gone."""
    raise typer.Exit(0 if _guard(lambda: _sweep(quiet)).ok else 1)


agent_app = typer.Typer(
    no_args_is_help=True,
    help="The opt-in LaunchAgent that runs `vastgpu sweep` at login and every 5 minutes.",
)
app.add_typer(agent_app, name="sweep-agent")


@agent_app.command("install")
def agent_install() -> None:
    """Write ~/Library/LaunchAgents/local.vastgpu.sweep.plist and load it (persistent: only
    when the owner asks)."""
    store = Store(Settings().home)
    path = _guard(lambda: sweep_agent.install(store))
    typer.echo(
        f"installed {path}: `vastgpu sweep` runs now, at every login and every "
        f"{sweep_agent.INTERVAL_S // 60} minutes; log: {store.logs_dir / sweep_agent.LOG_NAME}"
    )
    if not sweep_agent.key_file_ready():
        typer.echo(
            "warning: vastai's key file is missing or empty, and the agent cannot see "
            "VAST_API_KEY: run `vastai set api-key <key>` in your own terminal",
            err=True,
        )


@agent_app.command("uninstall")
def agent_uninstall() -> None:
    """Unload the agent and delete its plist."""
    removed = _guard(sweep_agent.uninstall)
    typer.echo(
        f"removed {sweep_agent.plist_path()}" if removed else "the sweep agent was not installed"
    )


@agent_app.command("status")
def agent_status() -> None:
    """Whether the agent is installed and loaded, its last exit code and its log."""
    s = _guard(lambda: sweep_agent.status(Store(Settings().home)))
    typer.echo(f"plist:  {s.path} ({'installed' if s.installed else 'not installed'})")
    typer.echo(f"loaded: {'yes' if s.loaded else 'no'}")
    if s.last_exit is not None:
        typer.echo(f"last exit code: {s.last_exit}")
    typer.echo(f"log:    {s.log}")


@app.command()
def ledger(
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
    reconcile: Annotated[
        bool,
        typer.Option(
            "--reconcile",
            help="First read the billed cost (bandwidth and storage included) of rentals "
            "closed in the last --days days from vast.ai's invoices, and record what changed.",
        ),
    ] = False,
    days: Annotated[float, typer.Option("--days", min=0.01)] = 14.0,
) -> None:
    """Every rental with its real price, hours and cost, and what vast.ai billed once read.
    Open rentals are flagged."""
    settings = Settings()
    store = Store(settings.home)
    if reconcile:
        rows, problem = _guard(lambda: billing.reconcile(store, CLOCK, days))
        if problem:
            fail(f"could not read vast.ai's invoices: {problem}")
        for down, billed, recorded in rows:
            if billed is None:
                typer.echo(f"{down.label} {down.instance_id}: not in the invoices yet")
            else:
                note = "recorded" if recorded else "unchanged"
                typer.echo(
                    f"{down.label} {down.instance_id}: {billing.describe(billed, down.cost)} "
                    f"({note})"
                )
    summary = _guard(
        lambda: summarize(store.records(), CLOCK.now(), settings.kaggle_weekly_gpu_hours)
    )
    if as_json:
        typer.echo(summary.model_dump_json(indent=2))
    else:
        typer.echo(
            f"{'start (UTC)':<16}  {'end (UTC)':<16}  {'label':<24} {'instance':>9} "
            f"{'offer':>9} {'$/h':>8} {'hours':>7} {'cost':>8} {'billed':>8} {'bandw.':>7}"
        )
        for r in summary.rentals:
            end = f"{r.ended_at:%Y-%m-%d %H:%M}" if r.ended_at else "OPEN"
            money = (
                f"{r.billed.total_usd:>8.2f} {r.billed.bandwidth_usd:>7.2f}"
                if r.billed
                else (f"{'-':>8} {'-':>7}")
            )
            typer.echo(
                f"{r.started_at:%Y-%m-%d %H:%M}  {end:<16}  {r.label:<24} {r.instance_id:>9} "
                f"{r.offer_id:>9} {r.dph:>8.4f} {r.hours:>7.3f} {r.cost:>8.2f} {money}"
            )
        closed = len(summary.rentals) - summary.open_count
        typer.echo(
            f"total: {closed} closed rental(s), {summary.closed_hours:.3f} h, "
            f"${summary.closed_cost:.2f} at dph (GPU and disk only)"
        )
        typer.echo(
            f"billed (bandwidth and storage included): {summary.billed_count} of {closed} "
            f"closed rental(s) read from vast.ai's invoices, ${summary.billed_total:.2f}"
            + (
                ""
                if summary.billed_count == closed
                else "; `vastgpu ledger --reconcile` reads the rest"
            )
        )
        if summary.kaggle_runs:
            typer.echo("")
            typer.echo(
                f"{'start (UTC)':<16}  {'end (UTC)':<16}  {'label':<24} {'kaggle kernel':<34} "
                f"{'shape':<16} {'status':<19} {'exit':>4} {'hours':>7}"
            )
            for k in summary.kaggle_runs:
                typer.echo(
                    f"{k.started_at:%Y-%m-%d %H:%M}  {k.ended_at:%Y-%m-%d %H:%M}  {k.label:<24} "
                    f"{k.kernel + ' v' + str(k.kernel_version):<34} {k.machine_shape:<16} "
                    f"{k.status:<19} {k.exit_code if k.exit_code is not None else '?':>4} "
                    f"{k.hours:>7.3f}"
                )
            typer.echo(
                f"Kaggle GPU hours, last 7 days: {summary.kaggle_hours_last_7_days:.2f} of an "
                f"assumed {summary.kaggle_weekly_quota_hours:g} h weekly quota "
                f"(VASTGPU_KAGGLE_WEEKLY_GPU_HOURS); `kaggle quota` shows Kaggle's own count"
            )
    for r in summary.rentals:
        if r.open:
            typer.echo(
                f"!!! OPEN RENTAL: {r.label} instance {r.instance_id} since "
                f"{r.started_at:%Y-%m-%d %H:%M} UTC, {r.hours:.2f} h and ~${r.cost:.2f} so far. "
                f"It may still be billing: vastgpu --project {r.project_dir} down "
                f"--stage {r.stage}",
                err=True,
            )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
