"""run-all: down on every exit path, pull even after a failed run, signals unwind cleanly."""

import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.conftest import INSTANCE_ID, PROJECT_TOML, Fake
from vastgpu.core.store import Store

VASTGPU = Path(sys.executable).with_name("vastgpu")
RUN_ALL = ("run-all", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5")
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]
# What the fake invoices bill instance 7835610 (tests/fixtures/synthetic_invoices.json).
BILLED = (
    "p2-kernels: billed: GPU $3.000 + storage $0.151 + bandwidth $0.410 "
    "(20.00 GB down, 0.50 GB up) = $3.56"
)


@pytest.mark.integration
def test_happy_path(fake: Fake) -> None:
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    verbs = [c[0] for c in fake.vastai_calls()]
    assert verbs.index("create") < verbs.index("destroy")
    assert "copy" not in verbs
    remote = [c[-1] for c in fake.ssh_calls()]
    assert sum("tar -xf - -C" in r for r in remote) == 1  # push
    assert sum("tar -cf - --" in r for r in remote) == 2  # two results paths
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()
    *_, ledger, billed = result.output.strip().splitlines()
    assert ledger.startswith("ledger: p2-kernels instance 7835610")
    # What vast.ai billed, bandwidth and storage included, and recorded in the ledger.
    assert billed.startswith(BILLED)
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down", "cost"]


@pytest.mark.integration
def test_failed_run_still_pulls_and_destroys(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SSH_EXIT", "3")
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 3
    pulls = [c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]]
    assert len(pulls) == 2
    assert fake.calls_named("destroy") == [DESTROY]
    assert not fake.state_file().exists()
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down", "cost"]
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


def _gone(pid: int, *, group: bool) -> bool:
    try:
        (os.killpg if group else os.kill)(pid, 0)
    except ProcessLookupError:
        return True
    return False


@contextmanager
def _running(fake: Fake, *args: str, **env: str) -> Iterator[subprocess.Popen[str]]:
    """The installed `vastgpu` command in a fresh process (real, not fake, time) and its own
    process group. However the test ends, vastgpu is stopped (SIGTERM, then SIGKILL) and
    reaped; a process that outlives that, its fake ssh included, is killed and fails the test."""
    pidfile = fake.root / "fake-ssh.pid"
    proc = subprocess.Popen(
        [str(VASTGPU), "--project", str(fake.project), *args],
        env={
            **os.environ,
            **fake.env,
            "VASTGPU_POLL_SECONDS": "0",
            "VASTGPU_INVOICE_WAIT_S": "0",
            "FAKE_SSH_PIDFILE": str(pidfile),
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:  # the way an owner stops it: vastgpu kills ssh and cleans up
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        if proc.stdout is not None:
            proc.stdout.close()
        leftovers = []
        if not _gone(proc.pid, group=True):
            os.killpg(proc.pid, signal.SIGKILL)
            leftovers.append(f"process group {proc.pid}")
        if pidfile.exists() and not _gone(ssh := int(pidfile.read_text()), group=False):
            os.kill(ssh, signal.SIGKILL)  # its own session: vastgpu starts ssh that way
            leftovers.append(f"fake ssh {ssh}")
        assert not leftovers, f"outlived the test (killed now): {leftovers}"


@pytest.mark.e2e
def test_installed_command_runs_the_whole_lifecycle(fake: Fake) -> None:
    with _running(fake, *RUN_ALL, "--yes") as proc:
        output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, output
    assert "remote: run done" in output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down", "cost"]
    assert output.strip().splitlines()[-1].startswith(BILLED)


@pytest.mark.e2e
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_mid_run_destroys(fake: Fake, sig: signal.Signals) -> None:
    with _running(fake, *RUN_ALL, "--yes", FAKE_SSH_HANG="1") as proc:
        assert proc.stdout is not None
        seen = []
        for line in proc.stdout:  # blocks until the remote run prints; ends if vastgpu exits
            seen.append(line)
            if line.strip() == "remote: hanging":
                break
        else:
            pytest.fail("the run never started:\n" + "".join(seen))
        proc.send_signal(sig)
        rest, _ = proc.communicate(timeout=30)  # on a timeout, _running kills the group
    output = "".join(seen) + rest

    assert proc.returncode == 130, output
    assert f"{sig.name} received: cleaning up" in output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [c for c in fake.ssh_calls() if "tar -cf - --" in c[-1]] == []  # no pull
    assert not fake.state_file().exists()
    assert [r.kind for r in Store(fake.home).records()] == ["up", "down", "cost"]  # all valid
    assert output.strip().splitlines()[-1].startswith(BILLED)  # read once, no waiting


@pytest.mark.e2e
def test_a_hung_run_is_stopped_and_reaped_when_the_test_stops_early(fake: Fake) -> None:
    """The cleanup itself: leave vastgpu polling a run that hangs on the instance, as a failing
    test would. Stopping it the owner's way still destroys the instance and leaves nothing
    running here (the run was detached on the instance, which is destroyed)."""
    with _running(fake, *RUN_ALL, "--yes", FAKE_SSH_HANG="1") as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.strip() == "remote: hanging":
                break
    assert _gone(proc.pid, group=True)
    assert proc.returncode == 130
    assert fake.calls_named("destroy") == [DESTROY]


@pytest.mark.integration
def test_run_all_on_an_image_without_rsync(
    fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The instance's shell sees tar, mkdir, bash and a few coreutils, and no rsync (nvidia/cuda
    images have none): push, run and pull all still work, through tar over ssh."""
    import shutil

    tools = tmp_path / "remote-bin"
    tools.mkdir()
    # tar and mkdir for push and pull; bash and coreutils for the detached run (ps and sleep
    # stand in here for Linux's /proc).
    for tool in ("tar", "mkdir", "bash", "tail", "head", "tr", "ps", "sleep"):
        found = shutil.which(tool)
        assert found is not None
        (tools / tool).symlink_to(found)
    assert shutil.which("rsync", path=str(tools)) is None
    remote_dir = tmp_path / "remote"
    fake.write_toml(
        PROJECT_TOML.replace('remote_dir = "/workspace/p2"', f'remote_dir = "{remote_dir}"')
        .replace('setup = "bash gpu/setup.sh"', 'setup = "test -f gpu/vastai.toml"')
        .replace(
            'run = "bash gpu/run_all.sh"',
            'run = "mkdir -p results && echo measured > results/out.txt"',
        )
    )
    monkeypatch.setenv("FAKE_SSH_EXEC", "1")
    monkeypatch.setenv("FAKE_SSH_REMOTE_PATH", str(tools))
    result = fake.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    assert (remote_dir / "gpu" / "vastai.toml").is_file()  # pushed and unpacked by tar
    assert (fake.project / "results" / "out.txt").read_text() == "measured\n"  # pulled
    assert "warning: results path 'profiles' did not come back" in result.output
    assert fake.calls_named("copy") == []
