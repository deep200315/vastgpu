"""run-all: down on every exit path, pull even after a failed run, signals unwind cleanly."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import INSTANCE_ID, Fake
from vastgpu.core.store import Store

VASTGPU = Path(sys.executable).with_name("vastgpu")
RUN_ALL = ("run-all", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5")
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]


@pytest.mark.integration
def test_happy_path(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    verbs = [c[0] for c in fake.vastai_calls()]
    assert verbs.index("create") < verbs.index("copy") < verbs.index("destroy")
    assert len(fake.calls_named("copy")) == 3  # push + two results paths
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()
    assert result.output.strip().splitlines()[-1].startswith("ledger: p2-kernels instance 7835610")


@pytest.mark.integration
def test_failed_run_still_pulls_and_destroys(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SSH_EXIT", "3")
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 3
    pulls = [c for c in fake.calls_named("copy") if c[2].startswith("local:")]
    assert len(pulls) == 2
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down"]
    assert fake.ledger_lines()[1]["reason"] == "run-all (exit 3)"


@pytest.mark.integration
def test_failed_push_destroys(fake: Fake) -> None:
    (fake.project / "dirty.txt").write_text("uncommitted\n")
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "uncommitted changes" in result.output
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()


@pytest.mark.integration
def test_without_yes_creates_and_destroys_nothing(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL)
    assert result.exit_code == 1
    assert fake.calls_named("create") == [] and fake.calls_named("destroy") == []


@pytest.mark.integration
def test_retries_down_and_reports_open_instance(fake: Fake) -> None:
    fake.scenario(stderr={"destroy instance": "synthetic_error_401.json"})
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert len(fake.calls_named("destroy")) == 3
    assert "INSTANCE MAY STILL BE RUNNING AND BILLING" in result.output
    assert fake.state_file().exists()


def _start(fake: Fake, *args: str, **env: str) -> subprocess.Popen[str]:
    """The installed `vastgpu` command in a fresh process, with real (not fake) time."""
    return subprocess.Popen(
        [str(VASTGPU), "--project", str(fake.project), *args],
        env={**os.environ, **fake.env, "VASTGPU_POLL_SECONDS": "0", **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


@pytest.mark.e2e
def test_installed_command_runs_the_whole_lifecycle(fake: Fake) -> None:
    proc = _start(fake, *RUN_ALL, "--yes")
    output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, output
    assert "remote: run done" in output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down"]
    assert output.strip().splitlines()[-1].startswith("ledger: p2-kernels instance 7835610")


@pytest.mark.e2e
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_mid_run_destroys(fake: Fake, sig: signal.Signals) -> None:
    proc = _start(fake, *RUN_ALL, "--yes", FAKE_SSH_HANG="1")
    assert proc.stdout is not None
    seen = []
    for line in proc.stdout:  # blocks until the remote run prints; ends if vastgpu exits first
        seen.append(line)
        if line.strip() == "remote: hanging":
            break
    else:
        pytest.fail("the run never started:\n" + "".join(seen))
    proc.send_signal(sig)
    try:
        rest, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        rest, _ = proc.communicate()
        pytest.fail("no exit 30 s after the signal:\n" + "".join(seen) + rest)
    output = "".join(seen) + rest

    assert proc.returncode == 130, output
    assert f"{sig.name} received: cleaning up" in output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [c for c in fake.calls_named("copy") if c[2].startswith("local:")] == []  # no pull
    assert not fake.state_file().exists()
    assert [r.kind for r in Store(fake.home).records()] == ["up", "down"]  # schema-valid
    assert output.strip().splitlines()[-1].startswith("ledger: p2-kernels instance 7835610")
