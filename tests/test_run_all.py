"""run-all: down on every exit path, pull even after a failed run, signals unwind cleanly."""

import os
import signal
import subprocess
import sys
import time

import pytest

from tests.conftest import INSTANCE_ID, Fake

RUN_ALL = ("run-all", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5")
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]


def test_happy_path(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    verbs = [c[0] for c in fake.vastai_calls()]
    assert verbs.index("create") < verbs.index("copy") < verbs.index("destroy")
    assert len(fake.calls_named("copy")) == 3  # push + two results paths
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()
    assert result.output.strip().splitlines()[-1].startswith("ledger: p2-kernels instance 7835610")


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


def test_failed_push_destroys(fake: Fake) -> None:
    (fake.project / "dirty.txt").write_text("uncommitted\n")
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "uncommitted changes" in result.output
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()


def test_without_yes_creates_and_destroys_nothing(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL)
    assert result.exit_code == 1
    assert fake.calls_named("create") == [] and fake.calls_named("destroy") == []


def test_retries_down_and_reports_open_instance(fake: Fake) -> None:
    fake.scenario(stderr={"destroy instance": "synthetic_error_401.json"})
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert len(fake.calls_named("destroy")) == 3
    assert "INSTANCE MAY STILL BE RUNNING AND BILLING" in result.output
    assert fake.state_file().exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_mid_run_destroys(fake: Fake, sig: signal.Signals) -> None:
    marker = fake.root / "remote-running"
    env = {**os.environ, **fake.env, "FAKE_SSH_HANG": str(marker)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "vastgpu.cli", "--project", str(fake.project), *RUN_ALL, "--yes"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 30
    while not marker.exists():
        assert proc.poll() is None, proc.stdout.read() if proc.stdout else ""
        assert time.monotonic() < deadline, "run never started"
        time.sleep(0.05)
    proc.send_signal(sig)
    output, _ = proc.communicate(timeout=30)

    assert proc.returncode == 130, output
    assert f"{sig.name} received: cleaning up" in output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [c for c in fake.calls_named("copy") if c[2].startswith("local:")] == []  # no pull
    assert not fake.state_file().exists()
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down"]
    assert output.strip().splitlines()[-1].startswith("ledger: p2-kernels instance 7835610")
