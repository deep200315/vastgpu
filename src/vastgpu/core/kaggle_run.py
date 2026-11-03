"""Kaggle stages: push (code as a private dataset, then a private script kernel), status, pull
(the kernel's output into the project, then the stage's after_pull), and run-all.

Kaggle is free in dollars but spends the account's weekly GPU quota, and uploading code is an
external action, so push and run-all refuse without --yes; only the owner runs them. Every
finished run gets a ledger record with its hours.
"""

import json
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from vastgpu.core import kaggle, remote
from vastgpu.core.kaggle import KernelStatus
from vastgpu.core.kaggle_script import (
    EXIT_FILE,
    SCRIPT_FILE,
    Archive,
    check_names,
    dataset_metadata,
    dataset_slug,
    kernel_metadata,
    kernel_slug,
    render_script,
)
from vastgpu.core.project import fill_env, get_any_stage
from vastgpu.core.rental import Ctx, say, warn
from vastgpu.core.store import summarize
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.project import KaggleStage
from vastgpu.schemas.records import KaggleRecord, KaggleRunState


def kaggle_stage(ctx: Ctx, name: str) -> KaggleStage:
    stage = get_any_stage(ctx.config, name)
    if not isinstance(stage, KaggleStage):
        raise VastgpuError(f"stage {name!r} runs on vast.ai, not Kaggle")
    return stage


def _user(ctx: Ctx) -> str:
    if not ctx.settings.kaggle_user:
        raise VastgpuError(
            "set VASTGPU_KAGGLE_USER to your Kaggle username (it names the private dataset "
            "and kernel; vastgpu never reads ~/.kaggle)"
        )
    return ctx.settings.kaggle_user


def _require_run(ctx: Ctx, label: str) -> KaggleRunState:
    state = ctx.store.read_kaggle(label)
    if state is None:
        raise VastgpuError(f"no Kaggle run recorded for {label}; run push first")
    return state


def kernel_env(
    ctx: Ctx, stage: KaggleStage, label: str, kernel: str, shas: list[str]
) -> dict[str, str]:
    """The VASTGPU_* variables a Kaggle run sees, plus the stage env with its templates filled.
    No VASTGPU_INSTANCE_ID or VASTGPU_DPH: nothing is rented, and {dph} is 0."""
    extra = ",".join(
        f"{r.name}={sha}" for r, sha in zip(ctx.config.extra_repos, shas[1:], strict=True)
    )
    env = {
        "VASTGPU_PROVIDER": "kaggle",
        "VASTGPU_LABEL": label,
        "VASTGPU_KERNEL": kernel,
        "VASTGPU_MACHINE_SHAPE": stage.machine_shape,
        "VASTGPU_GPU_NAME": stage.machine_shape,
        "VASTGPU_GIT_COMMIT": shas[0],
        "VASTGPU_EXTRA_COMMITS": extra,
    }
    values = {
        "dph": "0",
        "instance_id": "",
        "offer_id": "",
        "label": label,
        "git_commit": shas[0],
        "date": ctx.clock.now().strftime("%Y-%m-%d"),
        "image": "kaggle",
        "gpu_name": stage.machine_shape,
    }
    return env | fill_env(stage, values)


def _wait_dataset(ctx: Ctx, dataset: str, before: kaggle.DatasetStatus | None) -> int | None:
    """Until Kaggle has processed the new upload: a kernel started earlier would mount nothing
    or the previous version."""
    deadline = ctx.clock.monotonic() + ctx.settings.kaggle_dataset_timeout_s
    while True:
        now = kaggle.dataset_status(dataset)
        if now is not None:
            if now.status in kaggle.DATASET_FAILED:
                raise VastgpuError(f"Kaggle dataset {dataset} is {now.status}")
            newer = before is None or before.version is None or (now.version or 0) > before.version
            if now.status == "ready" and newer:
                return now.version
        if ctx.clock.monotonic() > deadline:
            seen = now.status if now else "not visible yet"
            raise VastgpuError(
                f"dataset {dataset} not ready after {ctx.settings.kaggle_dataset_timeout_s:.0f}s "
                f"({seen}); nothing was started"
            )
        ctx.clock.sleep(ctx.settings.kaggle_poll_seconds)


def push(ctx: Ctx, stage_name: str, yes: bool) -> KaggleRunState:
    stage = kaggle_stage(ctx, stage_name)
    label = ctx.config.label(stage.name)
    if not yes:
        raise VastgpuError(
            "refusing without --yes: push uploads this project's committed code to Kaggle "
            "(a private dataset) and starts a kernel on your weekly GPU quota"
        )
    if (open_run := ctx.store.read_kaggle(label)) is not None:
        raise VastgpuError(
            f"{label} already has kernel {open_run.kernel} v{open_run.kernel_version} pushed at "
            f"{open_run.pushed_at:%Y-%m-%d %H:%M} UTC and not pulled; pull it first"
        )
    user = _user(ctx)
    try:
        check_names(label)
    except ValueError as e:
        raise VastgpuError(str(e)) from None
    repos = [(ctx.config.project, ctx.project_dir, ctx.config.remote_dir)] + [
        (r.name, (ctx.project_dir / r.path).resolve(), r.remote_dir) for r in ctx.config.extra_repos
    ]
    shas = [remote.require_clean(path) for _, path, _ in repos]  # refuse before uploading
    dataset = f"{user}/{dataset_slug(label)}"
    kernel = f"{user}/{kernel_slug(label)}"
    ctx.store.ensure()
    with tempfile.TemporaryDirectory(dir=ctx.store.tmp_dir) as tmp:
        data, code = Path(tmp) / "dataset", Path(tmp) / "kernel"
        data.mkdir()
        code.mkdir()
        archives = []
        for (name, path, remote_dir), sha in zip(repos, shas, strict=True):
            archive = Archive(file=f"vastgpu-{name}-{sha[:12]}.tar.gz", remote_dir=remote_dir)
            remote.archive(path, data / archive.file)
            archives.append(archive)
        (data / "dataset-metadata.json").write_text(json.dumps(dataset_metadata(user, label)))
        before = kaggle.dataset_status(dataset)
        if before is None:
            say(f"creating private Kaggle dataset {dataset}")
            kaggle.dataset_create(data)
        else:
            say(f"new version of private Kaggle dataset {dataset}")
            kaggle.dataset_version(data, f"{ctx.config.project} @ {shas[0][:12]}")
        dataset_version = _wait_dataset(ctx, dataset, before)
        env = kernel_env(ctx, stage, label, kernel, shas)
        script = render_script(
            label=label,
            stage=stage,
            remote_dir=ctx.config.remote_dir,
            archives=archives,
            env=env,
        )
        (code / SCRIPT_FILE).write_text(script)
        metadata = kernel_metadata(user, label, stage)
        (code / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
        pushed_at = ctx.clock.now()
        version = kaggle.kernels_push(code, round(stage.timeout_hours * 3600))
    state = KaggleRunState(
        project=ctx.config.project,
        stage=stage.name,
        label=label,
        project_dir=str(ctx.project_dir),
        kernel=kernel,
        kernel_version=version,
        dataset=dataset,
        dataset_version=dataset_version,
        machine_shape=stage.machine_shape,
        timeout_hours=stage.timeout_hours,
        git_commit=shas[0],
        extra_commits={
            r.name: sha for r, sha in zip(ctx.config.extra_repos, shas[1:], strict=True)
        },
        pushed_at=pushed_at,
    )
    ctx.store.write_kaggle(state)
    say(
        f"pushed {ctx.config.project} @ {shas[0][:12]}: kernel {kernel} v{version} on "
        f"{stage.machine_shape if stage.gpu else 'CPU only'}, private, stops after "
        f"{stage.timeout_hours:g} h"
    )
    return state


def status(ctx: Ctx, stage_name: str) -> KernelStatus:
    state = _require_run(ctx, ctx.config.label(kaggle_stage(ctx, stage_name).name))
    return kaggle.kernels_status(state.kernel)


def wait(ctx: Ctx, stage_name: str) -> KernelStatus:
    stage = kaggle_stage(ctx, stage_name)
    state = _require_run(ctx, ctx.config.label(stage.name))
    limit = stage.timeout_hours * 3600 + ctx.settings.kaggle_queue_timeout_s
    deadline = ctx.clock.monotonic() + limit
    last = ""
    while True:
        now = kaggle.kernels_status(state.kernel)
        if now.status != last:
            say(f"kernel {state.kernel} v{state.kernel_version}: {now.status}")
            last = now.status
        if now.done:
            return now
        if ctx.clock.monotonic() > deadline:
            raise VastgpuError(
                f"kernel {state.kernel} still {now.status} after {limit:.0f}s; it runs on "
                f"Kaggle regardless: check later with `vastgpu status`, then `vastgpu pull`"
            )
        ctx.clock.sleep(ctx.settings.kaggle_poll_seconds)


def _report(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _ended(report: dict[str, Any] | None, fallback: datetime) -> datetime:
    """The script's own end time when it wrote one, else when vastgpu saw the run finished."""
    try:
        return datetime.fromisoformat(str(report["ended_at"])) if report else fallback
    except (KeyError, ValueError):
        return fallback


def pull(ctx: Ctx, stage_name: str) -> int:
    """Download the finished run's output, copy its results paths into the project, record it
    in the ledger, then run after_pull. Returns the stage's exit code (1 if unknown) or
    after_pull's when that fails."""
    stage = kaggle_stage(ctx, stage_name)
    label = ctx.config.label(stage.name)
    state = _require_run(ctx, label)
    final = kaggle.kernels_status(state.kernel)
    if not final.done:
        raise VastgpuError(f"kernel {state.kernel} is {final.status}; pull it once it finishes")
    seen_done = ctx.clock.now()
    missing: list[str] = []
    ctx.store.ensure()
    with tempfile.TemporaryDirectory(dir=ctx.store.tmp_dir) as tmp:
        out = Path(tmp)
        kaggle.kernels_output(state.kernel, out)
        report = _report(out / EXIT_FILE)
        log = out / f"{kernel_slug(label)}.log"
        if log.is_file():
            kept = ctx.store.logs_dir / f"{label}-kaggle-v{state.kernel_version}.log"
            shutil.copy2(log, kept)
            say(f"kernel log: {kept}")
        for path in stage.results:
            src, dst = out / path, ctx.project_dir / path
            if not src.exists():
                warn(f"warning: results path {path!r} did not come back")
                missing.append(path)
            elif src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
                say(f"pulled {path} -> {dst}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                say(f"pulled {path} -> {dst}")
    exit_code = report.get("exit_code") if report else None
    if report is None:
        warn(f"warning: {EXIT_FILE} did not come back, so the stage's exit code is unknown")
    elif report.get("error"):
        warn(f"warning: the kernel script reported: {report['error']}")
    ended = _ended(report, seen_done)
    record = KaggleRecord(
        label=label,
        project=state.project,
        stage=state.stage,
        project_dir=state.project_dir,
        kernel=state.kernel,
        kernel_version=state.kernel_version,
        dataset=state.dataset,
        dataset_version=state.dataset_version,
        machine_shape=state.machine_shape,
        git_commit=state.git_commit,
        extra_commits=state.extra_commits,
        started_at=state.pushed_at,
        ended_at=ended,
        hours=max(0.0, (ended - state.pushed_at).total_seconds() / 3600),
        status=final.status,
        exit_code=exit_code if isinstance(exit_code, int) else None,
        missing_results=missing,
    )
    ctx.store.append(record)
    ctx.store.clear_kaggle(label)
    week = summarize(
        ctx.store.records(), ctx.clock.now(), ctx.settings.kaggle_weekly_gpu_hours
    ).kaggle_hours_last_7_days
    say(
        f"ledger: {label} kaggle {state.kernel} v{state.kernel_version} {state.machine_shape} "
        f"{record.status} exit {record.exit_code} {record.hours:.3f} h; last 7 days "
        f"{week:.2f} of an assumed {ctx.settings.kaggle_weekly_gpu_hours:g} h (kaggle quota)"
    )
    code = record.exit_code if record.exit_code is not None else 1
    if stage.after_pull and len(missing) < len(stage.results):
        say(f"after_pull: {stage.after_pull}")
        after = subprocess.run(["bash", "-c", stage.after_pull], cwd=ctx.project_dir, check=False)
        if after.returncode != 0:
            warn(f"error: after_pull exited {after.returncode}")
            code = code or after.returncode
    return code


def run_all(ctx: Ctx, stage_name: str, yes: bool) -> int:
    """push, wait, pull. Nothing bills by the hour, so an interrupted wait only stops watching:
    the kernel keeps running on Kaggle and can be pulled later."""
    push(ctx, stage_name, yes)
    try:
        wait(ctx, stage_name)
    except KeyboardInterrupt:
        warn(
            "stopped waiting; the kernel keeps running on Kaggle. Later: "
            f"vastgpu --project {ctx.project_dir} status --stage {stage_name}, then pull"
        )
        return 130
    return pull(ctx, stage_name)
