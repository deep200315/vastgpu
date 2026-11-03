"""Kaggle stages, against the fake `kaggle`: the config, the uploaded files, push refusals,
status parsing, waiting, pulling and the ledger. With FAKE_KAGGLE_RUN_SCRIPT=1 the fake runs the
generated kernel script on the uploaded archives, so the script itself is tested end to end."""

import json
import tomllib
from pathlib import Path

import pytest

from tests.conftest import Fake, git
from vastgpu.core import kaggle
from vastgpu.core.kaggle_script import (
    Archive,
    check_names,
    dataset_metadata,
    kernel_metadata,
    render_script,
)
from vastgpu.schemas.project import KaggleStage, ProjectConfig

KAGGLE_TOML = """\
project = "pe"
remote_dir = "/workspace/pe"

[[stage]]
name = "tbench"
description = "Terminal-Bench tasks on Kaggle's free GPUs"
backend = "kaggle"
machine_shape = "NvidiaTeslaT4"
enable_internet = true
timeout_hours = 3.0
setup = "echo setup-ran"
run = "mkdir -p results && echo $VASTGPU_PROVIDER $VASTGPU_LABEL $SHAPE > results/out.txt"
results = ["results", "profiles"]
env = { SHAPE = "{gpu_name}", COST = "{dph}" }
after_pull = "test -f results/out.txt && touch after-pull-ran"
"""
STAGE = ("--stage", "tbench")
DONE = "KernelWorkerStatus.COMPLETE"


@pytest.fixture
def kg(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(KAGGLE_TOML)
    (fake.project / ".gitignore").write_text("results/\nprofiles/\nafter-pull-ran\n")
    git(fake.project, "add", "-A")
    git(fake.project, "commit", "-q", "-m", "ignore")
    monkeypatch.setenv("VASTGPU_KAGGLE_USER", "owner")
    return fake


def stage() -> KaggleStage:
    found = ProjectConfig.model_validate(tomllib.loads(KAGGLE_TOML)).stage("tbench")
    assert isinstance(found, KaggleStage)
    return found


def by_verb(f: Fake, *verb: str) -> list[list[str]]:
    return [c for c in f.kaggle_calls() if tuple(c[: len(verb)]) == verb]


# --- config and generated files ---------------------------------------------------------


@pytest.mark.unit
def test_kaggle_stage_config() -> None:
    s = stage()
    assert (s.backend, s.machine_shape, s.enable_internet, s.timeout_hours) == (
        "kaggle",
        "NvidiaTeslaT4",
        True,
        3.0,
    )
    base = tomllib.loads(KAGGLE_TOML)
    changes: list[tuple[dict[str, object], str]] = [
        ({"machine_shape": "NvidiaTeslaP100"}, "machine_shape"),  # retired, not in the docs list
        ({"gpu_names": ["T4"]}, "Extra inputs"),
        ({"env": {"VASTGPU_X": "1"}}, "reserved VASTGPU_"),
        ({"results": ["../up"]}, "relative"),
    ]
    for change, match in changes:
        data = {**base, "stage": [{**base["stage"][0], **change}]}
        with pytest.raises(ValueError, match=match):
            ProjectConfig.model_validate(data)
    no_internet_flag = {k: v for k, v in base["stage"][0].items() if k != "enable_internet"}
    with pytest.raises(ValueError, match="enable_internet"):
        ProjectConfig.model_validate({**base, "stage": [no_internet_flag]})


@pytest.mark.unit
def test_metadata_is_private_with_gpu_and_the_stage_shape() -> None:
    meta = kernel_metadata("owner", "pe-tbench", stage())
    assert meta["id"] == "owner/vastgpu-pe-tbench"
    assert meta["title"] == "vastgpu pe-tbench"  # slugifies to the id
    assert (meta["is_private"], meta["enable_gpu"], meta["enable_internet"]) == (True, True, True)
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["owner/vastgpu-pe-tbench-code"]
    assert (meta["language"], meta["kernel_type"], meta["code_file"]) == (
        "python",
        "script",
        "vastgpu_run.py",
    )
    data = dataset_metadata("owner", "pe-tbench")
    assert 6 <= len(data["title"]) <= 50
    assert data["licenses"] == [{"name": "other"}]
    with pytest.raises(ValueError, match="50 characters"):
        check_names("a-very-long-project-name-x-and-stage-name")


@pytest.mark.unit
def test_rendered_script_compiles_and_carries_the_stage() -> None:
    script = render_script(
        label="pe-tbench",
        stage=stage(),
        remote_dir="/workspace/pe",
        archives=[Archive(file="vastgpu-pe-abc.tar.gz", remote_dir="/workspace/pe")],
        env={"VASTGPU_PROVIDER": "kaggle", "QUOTE": 'it\'s "quoted"'},
    )
    compile(script, "vastgpu_run.py", "exec")
    assert "vastgpu-pe-abc.tar.gz" in script
    assert '\\\\"quoted\\\\"' in script or '\\"quoted\\"' in script


# --- the CLI's answers (contract) -------------------------------------------------------


def _fake_call(monkeypatch: pytest.MonkeyPatch, out: str) -> None:
    monkeypatch.setattr(kaggle, "call", lambda args, timeout=0: out)


@pytest.mark.unit
@pytest.mark.contract
@pytest.mark.parametrize(
    ("printed", "status", "done"),
    [
        ('owner/k has status "KernelWorkerStatus.RUNNING"\n', "RUNNING", False),
        ('owner/k has status "KernelWorkerStatus.COMPLETE"\n', "COMPLETE", True),
        ('owner/k has status "complete"\n', "COMPLETE", True),  # an enum printed by name
        (
            'owner/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n',
            "CANCEL_ACKNOWLEDGED",
            True,
        ),
    ],
)
def test_kernel_status_lines(
    monkeypatch: pytest.MonkeyPatch, printed: str, status: str, done: bool
) -> None:
    _fake_call(monkeypatch, printed)
    found = kaggle.kernels_status("owner/k")
    assert (found.status, found.done, found.failure) == (status, done, None)


@pytest.mark.unit
@pytest.mark.contract
def test_kernel_status_failure_message_and_unknown_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_call(
        monkeypatch,
        'owner/k has status "KernelWorkerStatus.ERROR"\nFailure message: "Out of memory"\n',
    )
    assert kaggle.kernels_status("owner/k").failure == "Out of memory"
    for odd in ('owner/k has status "KernelWorkerStatus.SLEEPING"\n', "Not found\n"):
        _fake_call(monkeypatch, odd)
        with pytest.raises(kaggle.KaggleError):
            kaggle.kernels_status("owner/k")


@pytest.mark.unit
@pytest.mark.contract
def test_uploads_need_their_success_line_and_must_stay_private(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_call(monkeypatch, "Dataset creation error: Slug is already in use\n")  # exit 0
    with pytest.raises(kaggle.KaggleError, match="Slug is already in use"):
        kaggle.dataset_create(tmp_path)
    _fake_call(monkeypatch, "Your public Dataset is being created. Please check progress at u\n")
    with pytest.raises(kaggle.KaggleError, match="PUBLIC"):
        kaggle.dataset_create(tmp_path)
    _fake_call(monkeypatch, "Kernel push error: Notebook not found\n")
    with pytest.raises(kaggle.KaggleError, match="Notebook not found"):
        kaggle.kernels_push(tmp_path, 60)
    _fake_call(monkeypatch, "Kernel version 7 successfully pushed.  Please check progress at u\n")
    assert kaggle.kernels_push(tmp_path, 60) == 7
    _fake_call(monkeypatch, '{"status": "ready", "current_version_number": 3}')
    assert kaggle.dataset_status("owner/d") == kaggle.DatasetStatus("ready", 3)


# --- push, status, pull, run-all (the fake kaggle) --------------------------------------


@pytest.mark.integration
def test_push_refusals_upload_nothing(kg: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    result = kg.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "refusing without --yes" in result.output
    monkeypatch.delenv("VASTGPU_KAGGLE_USER")
    assert "VASTGPU_KAGGLE_USER" in kg.invoke("push", *STAGE, "--yes").output
    monkeypatch.setenv("VASTGPU_KAGGLE_USER", "owner")
    (kg.project / "dirty.txt").write_text("x\n")
    assert "uncommitted changes" in kg.invoke("push", *STAGE, "--yes").output
    assert kg.kaggle_calls() == []


@pytest.mark.integration
def test_vast_commands_refuse_a_kaggle_stage(kg: Fake) -> None:
    for args in (("up", *STAGE, "--offer", "1", "--max-dph", "1", "--yes"), ("offers", *STAGE)):
        result = kg.invoke(*args)
        assert result.exit_code == 1
        assert "runs on Kaggle" in result.output
    result = kg.invoke("run-all", *STAGE, "--offer", "1", "--yes")
    assert "for vast.ai stages" in result.output
    assert kg.kaggle_calls() == []


@pytest.mark.integration
def test_push_creates_a_private_dataset_waits_for_it_then_pushes_the_kernel(kg: Fake) -> None:
    kg.kaggle_scenario(dataset_statuses=["blobs_received", "ready"])
    result = kg.invoke("push", *STAGE, "--yes")
    assert result.exit_code == 0, result.output
    verbs = [tuple(c[:2]) for c in kg.kaggle_calls()]
    assert verbs == [
        ("datasets", "status"),  # not there yet: create
        ("datasets", "create"),
        ("datasets", "status"),  # blobs_received
        ("datasets", "status"),  # ready
        ("kernels", "push"),
    ]
    (create,) = by_verb(kg, "datasets", "create")
    assert "-u" not in create and "--public" not in create  # private
    (push,) = by_verb(kg, "kernels", "push")
    assert push[-2:] == ["-t", "10800"]  # timeout_hours in seconds
    uploaded = kg.kaggle_state / "dataset-v1"
    sha = git(kg.project, "rev-parse", "HEAD").strip()
    assert (uploaded / f"vastgpu-pe-{sha[:12]}.tar.gz").is_file()  # the project slug
    assert json.loads((uploaded / "dataset-metadata.json").read_text())["id"] == (
        "owner/vastgpu-pe-tbench-code"
    )
    meta = json.loads((kg.kaggle_state / "kernel" / "kernel-metadata.json").read_text())
    assert (meta["is_private"], meta["machine_shape"]) == (True, "NvidiaTeslaT4")
    run = json.loads((kg.home / "kaggle" / "pe-tbench.json").read_text())
    assert (run["kernel"], run["kernel_version"], run["dataset_version"]) == (
        "owner/vastgpu-pe-tbench",
        1,
        1,
    )
    assert run["git_commit"] == sha
    again = kg.invoke("push", *STAGE, "--yes")  # not pulled yet
    assert "not pulled; pull it first" in again.output


@pytest.mark.integration
def test_push_stops_when_the_dataset_fails_to_process(kg: Fake) -> None:
    kg.kaggle_scenario(dataset_statuses=["failed"])
    result = kg.invoke("push", *STAGE, "--yes")
    assert result.exit_code == 1
    assert "is failed" in result.output
    assert by_verb(kg, "kernels", "push") == []
    assert not (kg.home / "kaggle" / "pe-tbench.json").exists()


@pytest.mark.integration
def test_run_all_runs_the_real_script_and_records_the_hours(
    kg: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_RUN_SCRIPT", "1")
    kg.kaggle_scenario(
        kernel_statuses=["KernelWorkerStatus.QUEUED", "KernelWorkerStatus.RUNNING", DONE]
    )
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 0, result.output
    # The script ran the stage with the VASTGPU_* variables and the filled env template.
    assert (kg.project / "results" / "out.txt").read_text() == "kaggle pe-tbench NvidiaTeslaT4\n"
    assert (kg.project / "after-pull-ran").exists()
    assert "warning: results path 'profiles' did not come back" in result.output
    log = kg.home / "logs" / "pe-tbench-kaggle-v1.log"
    assert "setup-ran" in log.read_text()
    (record,) = kg.ledger_lines()
    assert (record["kind"], record["status"], record["exit_code"]) == ("kaggle", "COMPLETE", 0)
    assert record["missing_results"] == ["profiles"]
    assert record["started_at"] == "2026-11-03T09:00:00Z"  # the fake clock at push
    assert record["hours"] >= 0
    assert not (kg.home / "kaggle" / "pe-tbench.json").exists()
    assert "last 7 days" in result.output

    ledger = kg.invoke("ledger")
    assert "owner/vastgpu-pe-tbench v1" in ledger.output
    assert "of an assumed 30 h weekly quota" in ledger.output

    # A second run uploads a new dataset version instead of a new dataset.
    second = kg.invoke("run-all", *STAGE, "--yes")
    assert second.exit_code == 0, second.output
    assert len(by_verb(kg, "datasets", "create")) == 1
    (version,) = by_verb(kg, "datasets", "version")
    assert version[version.index("-m") + 1].startswith("pe @ ")


@pytest.mark.integration
def test_a_failing_stage_still_comes_back_with_its_exit_code(
    kg: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg.write_toml(KAGGLE_TOML.replace('run = "mkdir', 'run = "exit 3; mkdir'))
    monkeypatch.setenv("FAKE_KAGGLE_RUN_SCRIPT", "1")
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 3
    (record,) = kg.ledger_lines()
    assert (record["status"], record["exit_code"]) == ("COMPLETE", 3)
    assert record["missing_results"] == ["results", "profiles"]
    assert not (kg.project / "after-pull-ran").exists()  # nothing came back to check


@pytest.mark.integration
def test_a_kernel_error_is_recorded_with_an_unknown_exit_code(kg: Fake) -> None:
    kg.kaggle_scenario(
        kernel_statuses=["KernelWorkerStatus.ERROR"], failure_message="Session timed out"
    )
    assert kg.invoke("push", *STAGE, "--yes").exit_code == 0
    status = kg.invoke("status", *STAGE)
    assert status.output.strip() == "ERROR (Session timed out)"
    result = kg.invoke("pull", *STAGE)
    assert result.exit_code == 1
    assert "vastgpu-exit.json did not come back" in result.output
    (record,) = kg.ledger_lines()
    assert (record["status"], record["exit_code"]) == ("ERROR", None)


@pytest.mark.integration
def test_pull_waits_for_the_kernel_and_wait_gives_up_after_the_timeout(kg: Fake) -> None:
    kg.kaggle_scenario(kernel_statuses=["KernelWorkerStatus.RUNNING"])
    assert kg.invoke("push", *STAGE, "--yes").exit_code == 0
    early = kg.invoke("pull", *STAGE)
    assert early.exit_code == 1
    assert "is RUNNING; pull it once it finishes" in early.output
    kg.invoke("ledger")
    assert kg.ledger_lines() == []
    # run-all's wait: 3 h of timeout plus 600 s of queue time on the fake clock, then stop.
    kg.clock.elapsed = 0.0
    (kg.home / "kaggle" / "pe-tbench.json").unlink()
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 1
    assert "still RUNNING after 11400s" in result.output
    assert (kg.home / "kaggle" / "pe-tbench.json").exists()  # kept, to pull later


@pytest.mark.integration
def test_check_reports_kaggle_and_the_username(kg: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    result = kg.invoke("check")
    assert "kaggle 2.2.5 at" in result.output
    assert "Kaggle user owner" in result.output
    assert "tbench (kaggle)" in result.output
    monkeypatch.delenv("VASTGPU_KAGGLE_USER")
    assert "VASTGPU_KAGGLE_USER is not set" in kg.invoke("check").output


@pytest.mark.integration
def test_no_kaggle_token_reaches_any_record(kg: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    canary = "kaggle-canary-" + "9e1d4c7b2a8f0365"  # pragma: allowlist secret (a fake token)
    token = Path(kg.env["HOME"]) / ".kaggle" / "kaggle.json"
    token.parent.mkdir(parents=True)
    token.write_text(json.dumps({"username": "owner", "key": canary}))
    monkeypatch.setenv("KAGGLE_KEY", canary)
    monkeypatch.setenv("FAKE_KAGGLE_RUN_SCRIPT", "1")
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 0, result.output
    written = [p for p in kg.home.rglob("*") if p.is_file()]
    written += [p for p in (kg.kaggle_state / "kernel").rglob("*") if p.is_file()]
    texts = [result.output, kg.kaggle_log.read_text(), *(p.read_text() for p in written)]
    assert all(canary not in text for text in texts)


# --- more inputs and CPU sessions (0.4.0) -----------------------------------------------


@pytest.mark.unit
def test_extra_datasets_and_kernel_sources_reach_the_metadata() -> None:
    base = tomllib.loads(KAGGLE_TOML)
    more = {
        "datasets": ["owner/p3-asr-slice"],
        "kernel_sources": ["owner/vastgpu-pe-finetune"],
    }
    config = ProjectConfig.model_validate({**base, "stage": [{**base["stage"][0], **more}]})
    found = config.stage("tbench")
    assert isinstance(found, KaggleStage)
    meta = kernel_metadata("owner", "pe-tbench", found)
    assert meta["dataset_sources"] == ["owner/vastgpu-pe-tbench-code", "owner/p3-asr-slice"]
    assert meta["kernel_sources"] == ["owner/vastgpu-pe-finetune"]
    for bad in (["no-owner"], ["owner/a", "owner/a"], ["owner/x/1"]):
        with pytest.raises(ValueError, match="owner/slug|duplicates"):
            ProjectConfig.model_validate({**base, "stage": [{**base["stage"][0], "datasets": bad}]})


@pytest.mark.unit
def test_a_cpu_session_asks_for_no_gpu_and_names_no_shape() -> None:
    base = tomllib.loads(KAGGLE_TOML)
    config = ProjectConfig.model_validate(
        {**base, "stage": [{**base["stage"][0], "machine_shape": "cpu"}]}
    )
    found = config.stage("tbench")
    assert isinstance(found, KaggleStage)
    assert not found.gpu
    meta = kernel_metadata("owner", "pe-tbench", found)
    assert meta["enable_gpu"] is False
    assert "machine_shape" not in meta


@pytest.mark.integration
def test_cpu_sessions_spend_no_gpu_quota_in_the_ledger(
    kg: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg.write_toml(KAGGLE_TOML.replace('machine_shape = "NvidiaTeslaT4"', 'machine_shape = "cpu"'))
    monkeypatch.setenv("FAKE_KAGGLE_RUN_SCRIPT", "1")
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 0, result.output
    assert "CPU only" in result.output
    (record,) = kg.ledger_lines()
    assert record["machine_shape"] == "cpu"
    meta = json.loads((kg.kaggle_state / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False
    summary = json.loads(kg.invoke("ledger", "--json").output)
    assert summary["kaggle_hours_last_7_days"] == 0.0


@pytest.mark.integration
def test_the_script_takes_the_folders_kaggle_unpacks_uploads_into(
    kg: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (first real Kaggle run): the dataset held vastgpu-<repo>-<sha>/ folders on a
    read-only mount, not the uploaded archives, and the script stopped in 8 s."""
    kg.write_toml(KAGGLE_TOML.replace('setup = "echo setup-ran"', 'setup = "touch writable"'))
    kg.kaggle_scenario(unpack_archives=True)
    monkeypatch.setenv("FAKE_KAGGLE_RUN_SCRIPT", "1")
    result = kg.invoke("run-all", *STAGE, "--yes")
    assert result.exit_code == 0, result.output
    uploaded = kg.kaggle_state / "dataset-v1"
    assert not list(uploaded.glob("*.tar.gz"))
    assert [p.name for p in uploaded.iterdir() if p.is_dir()][0].startswith("vastgpu-pe-")
    assert (kg.project / "results" / "out.txt").read_text() == "kaggle pe-tbench NvidiaTeslaT4\n"
    (record,) = kg.ledger_lines()
    assert (record["status"], record["exit_code"]) == ("COMPLETE", 0)
    (create,) = by_verb(kg, "datasets", "create")
    assert "-t" in create  # tabular files are kept as they are
