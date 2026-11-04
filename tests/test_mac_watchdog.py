"""watchdog = "mac": a detached process on this Mac destroys a VM at create + max_hours, for VMs
that get no destroy-only key. Unit tests drive the watcher with a fake clock and a fake vast.ai
client; integration tests run the CLI in this process with a fake watcher; the e2e tests start
the real detached process against the fake vastai, and fail if one outlives its test."""

import contextlib
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.conftest import FIXTURES, INSTANCE_ID, Fake, FakeClock
from tests.test_pair import MODEL, PAIR_TOML, RUNNER, SCENARIO, runs
from tests.test_pair import RUN_ALL as PAIR_RUN_ALL
from tests.test_run_all import _running
from tests.test_vm import UP, VM_TOML
from vastgpu.core import mac_watchdog, rental, vastai
from vastgpu.core.mac_watchdog import ProcessWatcher, Stopped, watch
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastaiError
from vastgpu.schemas.project import ProjectConfig
from vastgpu.schemas.records import DownRecord, InstanceState, UpRecord
from vastgpu.schemas.vast import Instance

MAC_TOML = VM_TOML.replace("vm = true", 'vm = true\nwatchdog = "mac"')
LABEL = "p2-kernels"
START = FakeClock().start  # 2026-11-03 09:00 UTC
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]
RUNNING = vastai.parse_instance(
    vastai.Output((FIXTURES / "synthetic_instance_running.json").read_text(), "")
)


def state(**changes: object) -> InstanceState:
    base: dict[str, object] = {
        "project": "p2",
        "stage": "kernels",
        "label": LABEL,
        "project_dir": "/p",
        "instance_id": INSTANCE_ID,
        "offer_id": 2001,
        "started_at": START,
        "max_dph": 2.5,
        "max_hours": 2.5,
        "vm": True,
        "watchdog": "mac",
        "dph": 1.25,
    }
    return InstanceState.model_validate(base | changes)


@dataclass
class FakeClient:
    """vast.ai for one instance: running until enough destroys, after scripted errors."""

    clock: FakeClock
    alive: bool = True
    errors: list[str] = field(default_factory=list)  # raised by the next calls, in order
    destroys_needed: int = 1
    calls: list[tuple[str, float]] = field(default_factory=list)  # (verb, fake seconds)

    def _call(self, verb: str) -> None:
        self.calls.append((verb, self.clock.elapsed))
        if self.errors:
            raise VastaiError(self.errors.pop(0))

    def show(self, instance_id: int) -> Instance | None:
        self._call("show")
        return RUNNING if self.alive else None

    def destroy(self, instance_id: int) -> None:
        self._call("destroy")
        self.destroys_needed -= 1
        self.alive = self.destroys_needed > 0


@dataclass
class Run:
    store: Store
    clock: FakeClock
    client: FakeClient
    log: list[str]

    def watch(self, deadline: datetime, held: list[int] | None = None) -> DownRecord | None:
        return watch(
            self.store,
            LABEL,
            INSTANCE_ID,
            deadline,
            clock=self.clock,
            client=self.client,
            log=self.log.append,
            hold=lambda: held.append(len(self.store.records())) if held is not None else None,
        )

    def sleeps_after(self, seconds: float) -> list[float]:
        total, after = 0.0, []
        for s in self.clock.sleeps:
            if total >= seconds:
                after.append(s)
            total += s
        return after


@pytest.fixture
def run(tmp_path: Path) -> Run:
    store = Store(tmp_path / "home")
    store.write_state(state())
    clock = FakeClock()
    return Run(store, clock, FakeClient(clock), [])


DEADLINE = START + timedelta(hours=2.5)


# the watcher, on a fake clock and a fake client --------------------------------------------


@pytest.mark.unit
def test_it_sleeps_to_the_deadline_a_minute_at_a_time_then_destroys(run: Run) -> None:
    held: list[int] = []
    record = run.watch(DEADLINE, held)
    assert max(run.clock.sleeps) == 60 and sum(run.clock.sleeps) == 9000
    assert run.client.calls == [("show", 9000), ("destroy", 9000), ("show", 9000)]
    assert record is not None
    assert (record.hours, record.cost, record.reason) == (
        2.5,
        2.5 * 1.25,
        "mac watchdog: deadline 2026-11-03T11:30:00Z",
    )
    assert run.store.read_state(LABEL) is None
    assert [r.kind for r in run.store.records()] == ["down"]
    assert held == [0]  # stops were held off before the ledger write, not after
    assert run.log[0].startswith(f"watching instance {INSTANCE_ID} (p2-kernels): destroys it at ")
    assert "deadline 2026-11-03T11:30:00Z reached" in run.log
    assert run.log[-1] == "ledger: down after 2.500 h, $3.12 at $1.2500/h"


@pytest.mark.unit
def test_a_mac_that_slept_through_the_deadline_destroys_as_soon_as_it_wakes(run: Run) -> None:
    class SleepingMac(FakeClock):
        def sleep(self, seconds: float) -> None:  # the third minute lasts 4 hours (lid shut)
            super().sleep(seconds if len(self.sleeps) != 2 else 4 * 3600)

    run.clock = run.client.clock = SleepingMac()
    record = run.watch(DEADLINE)
    assert run.clock.sleeps == [60, 60, 4 * 3600]
    assert [verb for verb, _ in run.client.calls] == ["show", "destroy", "show"]
    assert record is not None and record.hours == pytest.approx(4 + 2 / 60)
    past = Run(run.store, FakeClock(), FakeClient(FakeClock()), [])
    past.store.write_state(state())
    past.watch(START - timedelta(minutes=1))  # a deadline already passed: no sleep at all
    assert past.clock.sleeps == []


@pytest.mark.unit
def test_an_instance_already_gone_is_not_destroyed(run: Run) -> None:
    run.client.alive = False
    record = run.watch(DEADLINE)
    assert [verb for verb, _ in run.client.calls] == ["show"]
    assert "the instance was already gone" in run.log
    assert record is not None and record.reason.endswith(", already gone")

    # down closed the rental already: nothing is written either
    again = Run(run.store, FakeClock(), FakeClient(FakeClock(), alive=False), [])
    assert again.watch(DEADLINE) is None
    assert [r.kind for r in run.store.records()] == ["down"]
    assert again.log[-1] == "vastgpu already closed this rental in the ledger"
    # a newer rental of the same label is not closed either
    run.store.write_state(state(instance_id=INSTANCE_ID + 1))
    assert again.watch(DEADLINE) is None
    assert run.store.read_state(LABEL) is not None


@pytest.mark.unit
def test_errors_are_retried_with_backoff_until_the_instance_is_gone(run: Run) -> None:
    run.client.errors = ["vastai show instance timed out after 300s"] * 8
    record = run.watch(DEADLINE)
    assert run.sleeps_after(9000) == [10, 20, 40, 80, 160, 300, 300, 300]  # never a tight loop
    assert [verb for verb, _ in run.client.calls][-3:] == ["show", "destroy", "show"]
    assert (
        run.log.count("error: vastai show instance timed out after 300s; trying again in 300 s")
        == 3
    )
    assert record is not None and record.reason == "mac watchdog: deadline 2026-11-03T11:30:00Z"


@pytest.mark.unit
def test_a_destroy_that_has_not_taken_yet_is_checked_and_sent_again(run: Run) -> None:
    run.client.destroys_needed = 2
    run.watch(DEADLINE)
    assert [verb for verb, _ in run.client.calls] == [
        "show", "destroy", "show", "show", "destroy", "show",
    ]  # fmt: skip
    assert run.sleeps_after(9000) == [10]
    assert "destroy sent; checking again in 10 s" in run.log


@pytest.mark.unit
def test_a_stop_while_waiting_destroys_nothing(run: Run) -> None:
    class StoppedClock(FakeClock):
        def sleep(self, seconds: float) -> None:
            super().sleep(seconds)
            if len(self.sleeps) == 3:  # SIGTERM from stop, as the handler raises it
                raise Stopped

    run.clock = StoppedClock()
    with pytest.raises(Stopped):
        run.watch(DEADLINE)
    assert run.client.calls == []
    assert run.store.read_state(LABEL) is not None and run.store.records() == []


@pytest.mark.unit
def test_a_price_never_read_back_is_taken_from_the_instance(run: Run) -> None:
    run.store.write_state(state(dph=None))
    record = run.watch(DEADLINE)
    up, down = run.store.records()
    assert isinstance(up, UpRecord) and (up.dph, up.watchdog) == (2.1, "mac")
    assert isinstance(down, DownRecord) and record is not None
    assert down.dph == record.dph == 2.1  # the ledger's copy adds only the writer's version

    run.store.write_state(state(dph=None))
    nothing = Run(run.store, FakeClock(), FakeClient(FakeClock(), alive=False), [])
    assert nothing.watch(DEADLINE) is None  # gone before any price was seen
    assert run.store.read_state(LABEL) is None
    assert "its price was never read back" in nothing.log[-1]


@pytest.mark.unit
def test_the_process_runs_under_caffeinate_where_there_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    argv = mac_watchdog.command(store, state(), DEADLINE)
    assert argv == [
        "/usr/bin/caffeinate", "-i", sys.executable, "-P", "-m", "vastgpu.core.mac_watchdog",
        "--home", str(tmp_path), "--label", LABEL, "--instance", str(INSTANCE_ID),
        "--deadline", "2026-11-03T11:30:00Z",
    ]  # fmt: skip
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert mac_watchdog.command(store, state(), DEADLINE)[:2] == [sys.executable, "-P"]


@pytest.mark.unit
def test_a_watchdog_on_the_mac_is_for_vm_stages_only() -> None:
    data = tomllib.loads(MAC_TOML)
    assert ProjectConfig.model_validate(data).vast_stage("kernels").watchdog == "mac"
    assert ProjectConfig.model_validate(tomllib.loads(VM_TOML)).vast_stage("kernels").watchdog == (
        "instance"
    )
    container = tomllib.loads(MAC_TOML.replace("vm = true", "vm = false"))
    container["stage"][0]["image"] = "nvidia/cuda:13.2.1-devel-ubuntu24.04"
    with pytest.raises(ValueError, match='watchdog = "mac" is for vm stages'):
        ProjectConfig.model_validate(container)
    data["stage"][0]["watchdog"] = "phone"
    with pytest.raises(ValueError, match="'instance' or 'mac'"):
        ProjectConfig.model_validate(data)


@pytest.mark.integration
def test_main_runs_it_with_the_real_client(fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    """The process's entry point in this process, against the fake vastai: a deadline already
    passed, so no sleep."""
    store = Store(fake.home)
    store.write_state(state(project_dir=str(fake.project)))
    before = signal.getsignal(signal.SIGTERM)
    args = ["--home", str(fake.home), "--label", LABEL, "--instance", str(INSTANCE_ID)]
    assert mac_watchdog.main([*args, "--deadline", "2026-11-03T11:30:00Z"]) == 0
    assert signal.getsignal(signal.SIGTERM) == before
    assert fake.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in fake.ledger_lines()] == ["down"]
    out = capsys.readouterr().out
    assert re.search(r"^\S+Z vastgpu-mac-watchdog watching instance 7835610 ", out, re.M)

    store.state_path(LABEL).write_text("{not json")  # a problem after the destroy: exit 1
    assert mac_watchdog.main([*args, "--deadline", "2026-11-03T11:30:00Z"]) == 1
    assert "error: VastgpuError: " in capsys.readouterr().out


# the CLI with a fake watcher -----------------------------------------------------------------


@pytest.fixture
def mac(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(MAC_TOML)
    fake.scenario(search="synthetic_offers_vm.json")
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    return fake  # and no watchdog key file


@pytest.mark.integration
def test_up_needs_no_key_and_starts_the_watcher_at_create(mac: Fake) -> None:
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert "Stage kernels is protected ONLY WHILE THIS MAC IS ON AND ONLINE" in out
    assert "(its clock starts at create)" in out
    noon = datetime(2026, 11, 3, 12, tzinfo=UTC)  # created at 09:00 + max_hours 3
    assert mac.watcher.starts == [(LABEL, INSTANCE_ID, noon)]
    assert f"Mac watchdog started (pid 4242): it destroys instance {INSTANCE_ID} at " in out
    saved = Store(mac.home).read_state(LABEL)
    assert saved is not None
    assert (saved.watchdog, saved.watchdog_pid, saved.deadline_utc) == ("mac", 4242, noon)
    (up,) = mac.ledger_lines()
    assert (up["kind"], up["vm"], up["watchdog"]) == ("up", True, "mac")
    onstart = (mac.state / "onstart.sh").read_text()
    assert "Mac watchdog destroys it" in onstart and "CONTAINER_API_KEY" not in onstart
    remote = [c[-1] for c in mac.ssh_calls()]
    # the VM's boot is waited out before its host key is pinned; then SSH answers. Nothing is
    # armed and no key is handed over.
    assert remote == [rental.BOOT_PROBE, "true"]
    assert not (mac.root / "remote-files").exists()
    assert mac.watcher.stops == []


@pytest.mark.integration
def test_down_stops_the_watcher_once_the_instance_is_gone(mac: Fake) -> None:
    assert mac.invoke(*UP, "--yes").exit_code == 0
    destroys_at_stop: list[int] = []
    mac.watcher.on_stop = lambda s: destroys_at_stop.append(len(mac.calls_named("destroy")))
    result = mac.invoke("down", "--stage", "kernels")
    assert result.exit_code == 0, result.output
    assert mac.watcher.stops == [4242] and destroys_at_stop == [1]
    assert "stopped the Mac watchdog (pid 4242)" in result.output
    assert [r["kind"] for r in mac.ledger_lines()] == ["up", "down"]


@pytest.mark.integration
def test_a_down_that_fails_leaves_the_watcher_watching(mac: Fake) -> None:
    assert mac.invoke(*UP, "--yes").exit_code == 0
    mac.scenario(
        search="synthetic_offers_vm.json", show_after_destroy="synthetic_instance_running.json"
    )
    result = mac.invoke("down", "--stage", "kernels")
    assert result.exit_code == 1
    assert "still shows status 'running' after destroy" in result.output
    assert mac.watcher.stops == []
    saved = Store(mac.home).read_state(LABEL)
    assert saved is not None and saved.watchdog_pid == 4242


@pytest.mark.integration
def test_run_all_that_cannot_destroy_says_the_mac_watchdog_still_watches(mac: Fake) -> None:
    mac.scenario(
        search="synthetic_offers_vm.json",
        remote_files=["results"],
        show_after_destroy="synthetic_instance_running.json",
    )
    result = mac.invoke("run-all", "--stage", "kernels", "--offer", "2001", "--max-dph", "2.5",
                        "--yes")  # fmt: skip
    assert result.exit_code == 1
    out = " ".join(result.output.split())
    assert "INSTANCE MAY STILL BE RUNNING AND BILLING" in out
    assert (
        "The Mac watchdog (pid 4242) is still watching: it destroys instance 7835610 at "
        "2026-11-03T12:00:00Z while this Mac is on and online" in out
    )
    assert mac.watcher.stops == []


@pytest.mark.integration
def test_a_down_after_the_watcher_closed_the_rental_adds_no_second_record(mac: Fake) -> None:
    assert mac.invoke(*UP, "--yes").exit_code == 0
    store = Store(mac.home)

    def the_deadline_came_first(s: InstanceState) -> None:  # the watcher's own ledger write
        mac_watchdog.close_ledger(
            store, s.label, s.instance_id, None, mac.clock, "mac watchdog: deadline", print
        )

    mac.watcher.on_stop = the_deadline_came_first
    result = mac.invoke("down", "--stage", "kernels")
    assert result.exit_code == 0, result.output
    assert "the Mac watchdog destroyed instance 7835610 and closed it in the ledger" in (
        result.output
    )
    assert [r["kind"] for r in mac.ledger_lines()] == ["up", "down"]
    assert mac.ledger_lines()[1]["reason"] == "mac watchdog: deadline"


@pytest.mark.integration
def test_a_watcher_that_does_not_start_destroys_the_instance(mac: Fake) -> None:
    mac.watcher.fail = "the Mac watchdog exited 1 as it started; log: x.log"
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "the Mac watchdog exited 1 as it started" in result.output
    assert mac.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in mac.ledger_lines()] == ["up", "down"]
    assert Store(mac.home).read_state(LABEL) is None


@pytest.mark.integration
def test_a_vm_whose_ssh_never_answers_is_destroyed_and_its_watcher_stopped(
    mac: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SSH_EXIT", "255")
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "no SSH after 90s (ssh exited 255" in result.output  # VASTGPU_VM_ARM_TIMEOUT_S
    assert mac.calls_named("destroy") == [DESTROY] and mac.watcher.stops == [4242]
    assert [r["kind"] for r in mac.ledger_lines()] == ["up", "down"]


@pytest.mark.integration
def test_run_all_starts_the_watcher_and_its_end_stops_it(mac: Fake) -> None:
    mac.scenario(search="synthetic_offers_vm.json", remote_files=["results"])
    result = mac.invoke("run-all", "--stage", "kernels", "--offer", "2001", "--max-dph", "2.5",
                        "--yes")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert len(mac.watcher.starts) == 1 and mac.watcher.stops == [4242]
    ((_, stage_run),) = runs(mac)
    assert "VASTGPU_DEADLINE_UTC=2026-11-03T12:00:00Z" in stage_run
    assert [r["kind"] for r in mac.ledger_lines()] == ["up", "down", "cost"]


@pytest.mark.integration
def test_a_pair_watches_its_runner_from_the_mac_and_its_model_box_inside(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E's pair: the A100 model box keeps its own watchdog, the VM runner gets the Mac's, and
    no key file is needed. The pair's deadline is the earlier of the two."""
    fake.write_toml(PAIR_TOML.replace("vm = true", 'vm = true\nwatchdog = "mac"'))
    fake.scenario(**SCENARIO)
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    result = fake.invoke(*PAIR_RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    runner_deadline = START + timedelta(hours=1.5)  # created at 09:00, --max-hours 1.5
    assert fake.watcher.starts == [("p2-runner", RUNNER, runner_deadline)]
    assert fake.watcher.stops == [4242]
    assert "protected ONLY WHILE THIS MAC IS ON AND ONLINE" in " ".join(result.output.split())
    probed = {
        Path(next(a for a in c if a.startswith("UserKnownHostsFile="))).name
        for c in fake.ssh_calls()
        if "vastgpu-watchdog armed" in c[-1]
    }
    assert probed == {str(MODEL)}  # only the model box arms a watchdog inside
    (_, runner_run) = runs(fake)[-1]
    assert "VASTGPU_PAIR_DEADLINE_UTC=2026-11-03T10:30:00Z" in runner_run
    ups = [r for r in fake.ledger_lines() if r["kind"] == "up"]
    assert sorted((r["label"], r["watchdog"]) for r in ups) == [
        ("p2-model", "instance"),
        ("p2-runner", "mac"),
    ]


# the real detached process ------------------------------------------------------------------


def watcher_pids(home: Path) -> list[int]:
    """Every process (caffeinate or the watcher under it) watching for this vastgpu home."""
    out = subprocess.run(
        ["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True, check=True
    ).stdout
    return [
        int(line.split(None, 1)[0])
        for line in out.splitlines()
        if mac_watchdog.MODULE in line and f"--home {home} " in line
    ]


def group_commands(pgid: int) -> list[str]:
    out = subprocess.run(
        ["ps", "-axww", "-o", "pgid=,command="], capture_output=True, text=True, check=True
    ).stdout
    rows = [line.strip().split(None, 1) for line in out.splitlines()]
    return [row[1] for row in rows if len(row) == 2 and row[0] == str(pgid)]


def wait_for(predicate: object, timeout: float = 30.0) -> bool:
    """Poll a condition the detached process makes true; no fixed sleep."""
    assert callable(predicate)
    until = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > until:
            return False
        time.sleep(0.05)
    return True


@pytest.fixture
def no_stray_watchers(fake: Fake) -> Iterator[None]:
    """However the test ends, no watcher it started survives it; one that does fails it."""
    yield
    strays = watcher_pids(fake.home)
    for pid in strays:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    assert strays == [], f"Mac watchdog processes outlived the test: {strays}"


PARENT = """\
import sys
from datetime import datetime
from pathlib import Path
from vastgpu.core.mac_watchdog import ProcessWatcher
from vastgpu.core.store import Store
store = Store(Path(sys.argv[1]))
state = store.read_state("p2-kernels")
print(ProcessWatcher().start(store, state, datetime.fromisoformat(sys.argv[2])))
"""


@pytest.mark.e2e
@pytest.mark.usefixtures("no_stray_watchers")
def test_the_detached_watcher_destroys_after_its_parent_has_exited(fake: Fake) -> None:
    store = Store(fake.home)
    store.write_state(state(project_dir=str(fake.project), started_at=datetime.now(UTC)))
    deadline = datetime.now(UTC) + timedelta(seconds=6)
    parent = subprocess.run(
        [sys.executable, "-c", PARENT, str(fake.home), deadline.isoformat()],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    parent_exited = time.time()
    pid = int(parent.stdout)
    assert parent_exited < deadline.timestamp()  # so the destroy cannot be the parent's
    assert fake.calls_named("destroy") == []

    log = mac_watchdog.log_path(store, LABEL, INSTANCE_ID)
    assert wait_for(lambda: "ledger: down" in log.read_text()), log.read_text()
    destroyed = fake.state / "destroyed"
    assert destroyed.stat().st_mtime >= max(parent_exited, deadline.timestamp() - 1)
    assert fake.calls_named("destroy") == [DESTROY]
    (down,) = fake.ledger_lines()
    assert down["reason"] == f"mac watchdog: deadline {mac_watchdog.utc(deadline)}"
    assert store.read_state(LABEL) is None
    assert wait_for(lambda: not mac_watchdog._alive(pid))
    text = log.read_text()
    for step in ("watching instance", "reached", "destroying instance", "the instance is gone"):
        assert step in text
    assert re.search(r"\bpid \d+\b", text)


@pytest.mark.e2e
@pytest.mark.usefixtures("no_stray_watchers")
def test_stop_ends_the_detached_watcher_and_its_caffeinate(fake: Fake) -> None:
    store = Store(fake.home)
    started = state(project_dir=str(fake.project), started_at=datetime.now(UTC))
    store.write_state(started)
    watcher = ProcessWatcher()
    pid = watcher.start(store, started, datetime.now(UTC) + timedelta(hours=1))
    running = started.model_copy(update={"watchdog_pid": pid})
    assert mac_watchdog.is_watcher(pid, INSTANCE_ID)
    assert not mac_watchdog.is_watcher(pid, INSTANCE_ID + 1)
    group = group_commands(pid)
    if sys.platform == "darwin":  # macOS caffeinate keeps the pid for the watcher and forks
        assert len(group) == 2  # itself beside it, holding the assertion on its behalf
        assert any(
            c.startswith("/usr/bin/caffeinate -i ") and mac_watchdog.MODULE in c for c in group
        )
    assert any(mac_watchdog.MODULE in c and "caffeinate" not in c for c in group)

    assert watcher.stop(running) is True
    assert watcher_pids(fake.home) == [] and group_commands(pid) == []
    log = mac_watchdog.log_path(store, LABEL, INSTANCE_ID).read_text()
    assert "stopped by vastgpu" in log
    assert fake.calls_named("destroy") == [] and fake.calls_named("show") == []
    assert store.read_state(LABEL) == started  # stop leaves the rental to down
    assert watcher.stop(running) is False  # no longer running: nothing to stop


@pytest.mark.e2e
@pytest.mark.usefixtures("no_stray_watchers")
def test_the_installed_run_all_starts_a_real_watcher_and_stops_it_at_the_end(
    fake: Fake,
) -> None:
    fake.write_toml(MAC_TOML)
    fake.scenario(search="synthetic_offers_vm.json", remote_files=["results"])
    args = ("run-all", "--stage", "kernels", "--offer", "2001", "--max-dph", "2.5", "--yes")
    with _running(fake, *args) as proc:
        output, _ = proc.communicate(timeout=90)
    assert proc.returncode == 0, output
    started = re.search(r"Mac watchdog started \(pid (\d+)\)", output)
    assert started is not None, output
    assert f"stopped the Mac watchdog (pid {started.group(1)})" in output
    assert not mac_watchdog._alive(int(started.group(1)))
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down", "cost"]
    assert fake.ledger_lines()[0]["watchdog"] == "mac"
