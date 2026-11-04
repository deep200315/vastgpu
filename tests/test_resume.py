"""`vastgpu resume`, and run-all on a stage with a rental recorded: carrying a rental on after the
Mac that drove it died (a power cut). The CLI runs in this process against the fake vastai and
ssh on a fake clock; the e2e test kills a real `vastgpu run-all` mid-run and resumes it."""

import fcntl
import json
import os
import signal
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import INSTANCE_ID, PROJECT_TOML, Fake, FakeClock
from tests.test_mac_watchdog import MAC_TOML
from tests.test_pair import MODEL, PAIR_TOML, RUNNER, SCENARIO, destroyed
from tests.test_run_all import RUN_ALL, _running
from tests.test_vm import UP
from vastgpu.config import Settings
from vastgpu.core import remote_run
from vastgpu.core.store import Store
from vastgpu.core.sweep import deadline_of
from vastgpu.schemas.records import InstanceState

FAKE_START = FakeClock().start
STAGE = ("--stage", "kernels")
LABEL = "p2-kernels"
RUN_ID = "20261103T090100Z-abc123"


def store(fake: Fake) -> Store:
    return Store(fake.home)


def state(fake: Fake, label: str = LABEL) -> InstanceState:
    found = store(fake).read_state(label)
    assert found is not None
    return found


def launches(fake: Fake) -> list[str]:
    return [r[0] for c in fake.ssh_calls() if (r := remote_run.launched(c[-1])) is not None]


def on_box(fake: Fake, instance: int = INSTANCE_ID, run_id: str = RUN_ID) -> None:
    """The run was launched on the instance before the Mac died (the fake ssh's record)."""
    folder = fake.state / "runs" / str(instance)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{run_id}.json").write_text(json.dumps({"command": "x", "polls": 0}))


def died_at(fake: Fake, phase: str, **changes: Any) -> InstanceState:
    """A rental whose vastgpu died in `phase`: up (and pushed) for real, then the state file as
    that vastgpu left it."""
    assert fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes").exit_code == 0
    if phase in ("pushed", "running"):
        assert fake.invoke("push", *STAGE).exit_code == 0
    if phase == "running":
        changes = {"run_id": RUN_ID} | changes
    left = state(fake).model_copy(update={"phase": phase, **changes})
    store(fake).write_state(left)
    return left


def kinds(fake: Fake) -> list[str]:
    return [r["kind"] for r in fake.ledger_lines()]


# a single stage --------------------------------------------------------------------------------


@pytest.mark.integration
def test_a_run_still_going_is_waited_for_then_pulled_and_downed(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    died_at(fake, "running")
    on_box(fake)
    monkeypatch.setenv("FAKE_SSH_RUN", "polls:2")
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 0, result.output
    assert f"resuming {LABEL}: instance {INSTANCE_ID}, phase running" in result.output
    assert f"re-attaching to run {RUN_ID}" in result.output
    assert "remote: working 2" in result.output and "remote: run done" in result.output
    assert launches(fake) == []  # never a second run
    assert len([c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]]) == 2  # pulled
    assert len(fake.calls_named("destroy")) == 1
    assert kinds(fake) == ["up", "down", "cost"]
    assert fake.ledger_lines()[1]["reason"] == "resume (exit 0)"
    assert not fake.state_file().exists()
    log = next((fake.home / "logs").glob(f"{LABEL}-*-{RUN_ID}.log")).read_text()
    assert log.count("remote: working 1") == 1 and "remote: run done" in log


@pytest.mark.integration
def test_a_run_that_finished_while_the_mac_was_off_is_pulled(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    died_at(fake, "running")
    on_box(fake)
    monkeypatch.setenv("FAKE_SSH_EXIT", "3")
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 3, result.output
    assert "remote exit code 3" in result.output
    assert len([c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]]) == 2
    assert kinds(fake) == ["up", "down", "cost"]


@pytest.mark.integration
def test_a_run_that_crashed_is_pulled_and_downed_with_exit_1(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    died_at(fake, "running")
    on_box(fake)
    monkeypatch.setenv("FAKE_SSH_RUN", "crash")
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 1
    assert f"run {RUN_ID} on instance {INSTANCE_ID} died without an exit code" in result.output
    assert len([c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]]) == 2  # what is there
    assert len(fake.calls_named("destroy")) == 1


@pytest.mark.integration
def test_a_box_that_is_gone_is_closed_in_the_ledger(fake: Fake) -> None:
    died_at(fake, "running")
    fake.scenario(show=["synthetic_instance_gone.json"])  # its watchdog destroyed it
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 1
    assert f"instance {INSTANCE_ID} is gone (its watchdog or vast.ai destroyed it)" in (
        result.output
    )
    assert [c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]] == []  # nothing to pull
    assert kinds(fake)[:2] == ["up", "down"]
    assert fake.ledger_lines()[1]["reason"] == "resume: the instance was already gone (exit 1)"
    assert not fake.state_file().exists()


@pytest.mark.integration
def test_a_box_stuck_booting_past_its_boot_timeout_is_destroyed(fake: Fake) -> None:
    """The Mac died while the instance was loading; the boot timeout (60 s here) counts from
    create, so resuming 2 minutes later destroys it at the first answer."""
    created = InstanceState(
        project="p2", stage="kernels", label=LABEL, project_dir=str(fake.project),
        instance_id=INSTANCE_ID, offer_id=1001, max_dph=2.5, max_hours=3.0,
        started_at=fake.clock.now() - timedelta(minutes=2), phase="created",
        boot_timeout_s=60, arm_timeout_s=30, gpu_name="H100 SXM", num_gpus=1,
    )  # fmt: skip
    store(fake).write_state(created)
    fake.scenario(show=["synthetic_instance_loading.json"])
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 1
    assert "not running 60s after create" in result.output
    assert len(fake.calls_named("destroy")) == 1
    assert kinds(fake)[:2] == ["up", "down"]  # the price was read once, then closed


@pytest.mark.integration
def test_a_box_still_booting_is_brought_up_pushed_and_run(fake: Fake) -> None:
    created = InstanceState(
        project="p2", stage="kernels", label=LABEL, project_dir=str(fake.project),
        instance_id=INSTANCE_ID, offer_id=1001, max_dph=2.5, max_hours=3.0,
        started_at=fake.clock.now() - timedelta(seconds=10), phase="created",
        boot_timeout_s=60, arm_timeout_s=30, gpu_name="H100 SXM", num_gpus=1,
    )  # fmt: skip
    store(fake).write_state(created)
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 0, result.output
    assert "watchdog armed" in result.output
    assert len([c for c in fake.ssh_calls() if "tar -xf - -C" in c[-1]]) == 1  # pushed
    assert len(launches(fake)) == 1 and "remote: run done" in result.output
    assert kinds(fake) == ["up", "down", "cost"]


@pytest.mark.integration
def test_a_rental_up_but_not_pushed_is_pushed_and_run(fake: Fake) -> None:
    died_at(fake, "up")
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 0, result.output
    assert len([c for c in fake.ssh_calls() if "tar -xf - -C" in c[-1]]) == 1
    assert len(launches(fake)) == 1


@pytest.mark.integration
def test_a_run_the_box_never_got_is_started_under_its_recorded_id(fake: Fake) -> None:
    died_at(fake, "running")  # recorded, but the Mac died before the launch reached the box
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 0, result.output
    assert launches(fake) == [RUN_ID]


@pytest.mark.integration
def test_run_all_on_a_stage_with_a_rental_recorded_resumes_it(fake: Fake) -> None:
    died_at(fake, "running")
    on_box(fake)
    creates = len(fake.calls_named("create"))
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    assert f"{LABEL} has a rental recorded already: resuming it, not renting another" in (
        result.output
    )
    assert len(fake.calls_named("create")) == creates
    assert kinds(fake) == ["up", "down", "cost"]


@pytest.mark.integration
def test_a_rental_another_vastgpu_drives_is_left_to_it(fake: Fake) -> None:
    died_at(fake, "running")
    lock = store(fake).lock_path(LABEL)
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 1
    assert f"another vastgpu is driving {LABEL} right now" in result.output
    assert fake.calls_named("destroy") == [] and fake.state_file().exists()


@pytest.mark.integration
def test_a_state_file_from_before_0_12_is_not_guessed_at(fake: Fake) -> None:
    died_at(fake, "running")
    store(fake).write_state(state(fake).model_copy(update={"phase": None}))
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 1
    assert "written by a vastgpu before 0.12.0" in result.output
    assert "down --stage kernels" in result.output
    assert fake.calls_named("destroy") == []


@pytest.mark.integration
def test_resume_restarts_a_mac_watchdog_that_died_with_the_mac(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.write_toml(MAC_TOML)
    fake.scenario(search="synthetic_offers_vm.json")
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    assert fake.invoke(*UP, "--yes").exit_code == 0
    assert fake.invoke("push", *STAGE).exit_code == 0
    store(fake).write_state(state(fake).model_copy(update={"phase": "running", "run_id": RUN_ID}))
    on_box(fake)
    fake.watcher.alive = False  # the power cut ended it
    result = fake.invoke("resume", *STAGE)
    assert result.exit_code == 0, result.output
    (first, again) = fake.watcher.starts
    assert first == again  # the same instance and the same deadline
    assert "restarted the Mac watchdog (pid 4243)" in result.output
    assert fake.watcher.stops == [4243]


# recorded timeouts and the deadline ------------------------------------------------------------


@pytest.mark.integration
def test_each_rental_records_the_timeouts_it_waits_with(fake: Fake) -> None:
    assert fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes").exit_code == 0
    up = state(fake)
    assert (up.phase, up.boot_timeout_s, up.arm_timeout_s) == ("up", 60, 30)  # VASTGPU_*_S


@pytest.mark.unit
def test_the_sweep_counts_a_rentals_own_timeouts_into_its_deadline() -> None:
    left = InstanceState(
        project="p2", stage="kernels", label=LABEL, project_dir="/p", instance_id=1,
        offer_id=1, max_dph=1.0, max_hours=2.0, started_at=FAKE_START, phase="created",
        boot_timeout_s=2700, arm_timeout_s=1800,
    )  # fmt: skip
    settings = Settings(home=Path("/nonexistent"))  # defaults: 1200 + 900 for a container
    assert deadline_of(left, settings) == FAKE_START + timedelta(hours=2, seconds=2700 + 1800)
    old = left.model_copy(update={"boot_timeout_s": None, "arm_timeout_s": None})
    assert deadline_of(old, settings) == FAKE_START + timedelta(hours=2, seconds=1200 + 900)


# a pair ------------------------------------------------------------------------------------------


@pytest.fixture
def pair(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(PAIR_TOML)
    fake.scenario(**SCENARIO)
    fake.watchdog_key()
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    return fake


def pair_side(fake: Fake, role: str, instance: int, **changes: Any) -> InstanceState:
    base = InstanceState(
        project="p2", stage=role, label=f"p2-{role}", project_dir=str(fake.project),
        instance_id=instance, offer_id=1, max_dph=2.5, max_hours=1.5,
        started_at=fake.clock.now() - timedelta(minutes=30), dph=1.0, vm=role == "runner",
        pair="p2-tbench", git_commit="0" * 40, boot_timeout_s=60, arm_timeout_s=30,
        deadline_utc=fake.clock.now() + timedelta(hours=1),
    )  # fmt: skip
    side = base.model_copy(update=changes)
    store(fake).write_state(side)
    return side


@pytest.mark.integration
def test_a_pair_whose_runner_was_running_is_waited_for_and_both_closed(pair: Fake) -> None:
    pair_side(pair, "model", MODEL, phase="ran", run_exit=0)
    pair_side(pair, "runner", RUNNER, phase="running", run_id=RUN_ID, pair_connected=True)
    on_box(pair, RUNNER)
    result = pair.invoke("resume", "--stage", "tbench")
    assert result.exit_code == 0, result.output
    assert f"re-attaching to run {RUN_ID} of runner" in result.output
    assert launches(pair) == []  # neither side starts again
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert (pair.project / "runs" / "pulled.txt").exists()
    assert (pair.project / "logs" / "model" / "pulled.txt").exists()
    assert kinds(pair).count("down") == 2


@pytest.mark.integration
def test_a_pair_whose_runner_is_gone_closes_both_without_a_new_run(pair: Fake) -> None:
    pair_side(pair, "model", MODEL, phase="ran", run_exit=0)
    pair_side(pair, "runner", RUNNER, phase="running", run_id=RUN_ID, pair_connected=True)
    pair.scenario(
        **SCENARIO
        | {"show_by_id": SCENARIO["show_by_id"] | {str(RUNNER): ["synthetic_instance_gone.json"]}}
    )
    result = pair.invoke("resume", "--stage", "tbench")
    assert result.exit_code == 1
    assert "p2-runner (instance 7835611) is gone; no new run starts" in result.output
    assert launches(pair) == []
    assert (pair.project / "logs" / "model" / "pulled.txt").exists()  # the model's logs
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert not pair.state_file("p2-model").exists() and not pair.state_file("p2-runner").exists()


# a real power cut ---------------------------------------------------------------------------------


@pytest.mark.e2e
def test_killing_run_all_mid_run_then_resuming_finishes_the_same_run(
    fake: Fake, tmp_path: Path
) -> None:
    """The installed vastgpu drives a run that the fake ssh really starts, detached, on this
    machine (FAKE_SSH_EXEC). SIGKILL to vastgpu's whole process group stands in for the power
    cut; the run goes on, and `vastgpu resume` waits for it, pulls its result and destroys."""
    remote_dir = tmp_path / "remote"
    go = tmp_path / "go"
    fake.write_toml(
        PROJECT_TOML.replace('remote_dir = "/workspace/p2"', f'remote_dir = "{remote_dir}"')
        .replace('setup = "bash gpu/setup.sh"', 'setup = "true"')
        .replace(
            'run = "bash gpu/run_all.sh"',
            f'run = "echo started; while [ ! -e {go} ]; do sleep 0.05; done; mkdir -p results; '
            f'echo measured > results/out.txt; echo finished; exit 3"',
        )
    )
    # Real time here: a watchdog deadline in the future, or resume's sweep (rightly) destroys it.
    fake.scenario(deadline_by_id={str(INSTANCE_ID): "2099-01-01T00:00:00Z"})
    env = {"FAKE_SSH_EXEC": "1", "VASTGPU_RUN_POLL_SECONDS": "0.1"}
    with _running(fake, *RUN_ALL, "--yes", **env) as driver:
        assert driver.stdout is not None
        for line in driver.stdout:
            if line.strip() == "started":
                break
        else:
            pytest.fail("the run never started")
        os.killpg(driver.pid, signal.SIGKILL)  # the power cut
        driver.wait(timeout=30)
    left = state(fake)
    assert left.phase == "running" and left.run_id is not None
    assert fake.calls_named("destroy") == []
    run_dir = fake.root / "user-home" / ".vastgpu-run" / left.run_id
    assert not (run_dir / "exit").exists()  # still going without its driver

    with _running(fake, "resume", *STAGE, **env) as resumer:
        assert resumer.stdout is not None
        seen = []
        for line in resumer.stdout:
            seen.append(line)
            if f"re-attaching to run {left.run_id}" in line:
                break
        go.touch()
        rest, _ = resumer.communicate(timeout=60)
    output = "".join(seen) + rest
    assert resumer.returncode == 3, output
    assert "finished" in output
    assert (fake.project / "results" / "out.txt").read_text() == "measured\n"  # pulled
    assert fake.calls_named("destroy") == [["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]]
    assert kinds(fake) == ["up", "down", "cost"]
    assert fake.ledger_lines()[1]["reason"] == "resume (exit 3)"
    log = next((fake.home / "logs").glob(f"{LABEL}-*-{left.run_id}.log")).read_text()
    assert log.splitlines() == ["started", "finished"]  # one log, across the cut
    assert (run_dir / "exit").read_text() == "3\n"
