"""`vastgpu sweep` and the sweep agent: a rental past its deadline is destroyed and closed
whether its watchdog ran or died with the Mac. Unit tests use a fake clock and a fake vast.ai
client; the CLI tests the fake vastai; the agent tests a fake launchctl and a temp HOME, so no
test touches the real launchd."""

import os
import plistlib
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import pytest

from tests.conftest import FAKES, FIXTURES, INSTANCE_ID, Fake, FakeClock, FakeWatcher
from vastgpu.config import Settings
from vastgpu.core import mac_watchdog, sweep_agent, vastai
from vastgpu.core.clock import Clock
from vastgpu.core.store import Store
from vastgpu.core.sweep import Report, deadline_of, sweep
from vastgpu.core.vastai import VastaiError
from vastgpu.schemas.records import (
    BilledCost,
    CostRecord,
    DownRecord,
    InstanceState,
)
from vastgpu.schemas.vast import Instance

NOW = FakeClock().start  # 2026-11-03 09:00 UTC
_running = vastai.parse_instance(
    vastai.Output((FIXTURES / "synthetic_instance_running.json").read_text(), "")
)
assert _running is not None
RUNNING: Instance = _running
RUNNER, MODEL = 101, 102
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]


def rental(instance_id: int = RUNNER, **changes: object) -> InstanceState:
    """By default E's runner, Mac-watched, created 05:00 for 2 h: past its deadline at 09:00."""
    base: dict[str, object] = {
        "project": "e",
        "stage": "harbor-runner",
        "label": "e-harbor-runner",
        "project_dir": "/p",
        "instance_id": instance_id,
        "offer_id": 1,
        "started_at": NOW - timedelta(hours=4),
        "max_dph": 1.0,
        "max_hours": 2.0,
        "vm": True,
        "watchdog": "mac",
        "watchdog_pid": 4242,
        "deadline_utc": NOW - timedelta(hours=2),
        "dph": 0.5,
        "phase": "running",
        "run_id": "20261103T050500Z-a1b2c3",
    }
    return InstanceState.model_validate(base | changes)


def model_box(**changes: object) -> InstanceState:
    """E's model box, its watchdog inside, armed with a deadline at 11:00: not due."""
    base: dict[str, object] = {
        "stage": "harbor-model",
        "label": "e-harbor-model",
        "vm": False,
        "watchdog": "instance",
        "watchdog_pid": None,
        "deadline_utc": NOW + timedelta(hours=2),
    }
    return rental(MODEL, **(base | changes))


@dataclass
class FakeClient:
    """vast.ai for several instances: the live ones answer running until destroyed."""

    clock: FakeClock
    alive: set[int] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)  # raised by the next calls, in order
    sticky: bool = False  # destroy takes no effect
    invoices: dict[int, BilledCost] = field(default_factory=dict)
    calls: list[tuple[str, int]] = field(default_factory=list)

    def _call(self, verb: str, instance_id: int) -> None:
        self.calls.append((verb, instance_id))
        if self.errors:
            raise VastaiError(self.errors.pop(0))

    def show(self, instance_id: int) -> Instance | None:
        self._call("show", instance_id)
        return RUNNING.model_copy(update={"id": instance_id}) if instance_id in self.alive else None

    def destroy(self, instance_id: int) -> None:
        self._call("destroy", instance_id)
        if not self.sticky:
            self.alive.discard(instance_id)

    def billed(
        self, downs: Sequence[DownRecord], clock: Clock
    ) -> tuple[dict[int, BilledCost], str | None]:
        found = {d.instance_id: self.invoices[d.instance_id] for d in downs if d.instance_id
                 in self.invoices}  # fmt: skip
        return found, None if len(found) == len(downs) else "not in the invoices yet"


@dataclass
class World:
    store: Store
    settings: Settings
    clock: FakeClock
    client: FakeClient
    watcher: FakeWatcher
    out: list[str]

    boot: str | None = "boot-1"  # this Mac's boot, as sysctl kern.boottime would give it

    def sweep(self, *, quiet: bool = False) -> Report:
        return sweep(
            self.store, self.settings, self.clock, self.client, self.watcher, self.out.append,
            quiet=quiet, boot=lambda: self.boot,
        )  # fmt: skip

    def log(self) -> str:
        return (self.store.logs_dir / "sweep.log").read_text()


@pytest.fixture
def world(tmp_path: Path) -> World:
    clock = FakeClock()
    settings = Settings(home=tmp_path / "home", poll_seconds=10, destroy_timeout_s=60)
    w = World(Store(settings.home), settings, clock, FakeClient(clock), FakeWatcher(), [])
    w.store.write_state(rental())
    w.store.write_state(model_box())
    w.client.alive = {RUNNER, MODEL}
    return w


# deadlines -------------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_deadline_is_the_recorded_one_or_the_latest_the_watchdog_could_have() -> None:
    settings = Settings(home=Path("/nonexistent"))  # defaults: boot 1200/2400 s, arm 900/1800 s
    start = NOW - timedelta(hours=4)
    assert deadline_of(rental(), settings) == NOW - timedelta(hours=2)  # recorded
    assert deadline_of(rental(deadline_utc=None), settings) == start + timedelta(hours=2)
    vm_inside = rental(deadline_utc=None, watchdog="instance", watchdog_pid=None)
    assert deadline_of(vm_inside, settings) == start + timedelta(hours=2, seconds=2400 + 1800)
    container = rental(deadline_utc=None, watchdog="instance", watchdog_pid=None, vm=False)
    assert deadline_of(container, settings) == start + timedelta(hours=2, seconds=1200 + 900)


# the sweep on a fake clock and a fake client ---------------------------------------------------


@pytest.mark.unit
def test_a_rental_past_its_deadline_is_destroyed_closed_and_billed(world: World) -> None:
    world.client.invoices = {RUNNER: BilledCost(gpu_usd=1.9, storage_usd=0.05, lines=2)}
    report = world.sweep()
    assert report.ok
    assert [(s.label, s.result) for s in report.swept] == [("e-harbor-runner", "destroyed")]
    assert [s.label for s, _ in report.pending] == ["e-harbor-model"]  # not due: untouched
    assert world.client.calls == [("show", RUNNER), ("destroy", RUNNER), ("show", RUNNER)]
    assert world.watcher.stops == [4242]  # a watchdog still running is stopped, after the destroy
    down, cost = world.store.records()
    assert isinstance(down, DownRecord) and isinstance(cost, CostRecord)
    assert (down.instance_id, down.hours, down.cost) == (RUNNER, 4.0, 2.0)
    assert down.reason == "sweep: past its deadline 2026-11-03T07:00:00Z (Mac watchdog)"
    assert cost.billed.total_usd == pytest.approx(1.95)
    assert world.store.read_state("e-harbor-runner") is None
    assert world.store.read_state("e-harbor-model") == model_box()
    assert "sweep: e-harbor-runner instance 101: destroyed" in world.out
    log = world.log()
    assert "2026-11-03T09:00:00Z e-harbor-runner instance 101: past its deadline" in log
    assert "billed: GPU $1.900 + storage $0.050" in log


@pytest.mark.unit
def test_an_instance_already_gone_is_closed_without_a_destroy(world: World) -> None:
    world.client.alive = {MODEL}
    report = world.sweep()
    assert [s.result for s in report.swept] == ["already gone"]
    assert world.client.calls == [("show", RUNNER)]
    (down,) = [r for r in world.store.records() if isinstance(r, DownRecord)]
    assert down.reason.endswith("(Mac watchdog), already gone")
    assert any("not in vast.ai's invoices yet (not in the invoices yet)" in o for o in world.out)


@pytest.mark.unit
def test_network_errors_are_retried(world: World) -> None:
    world.client.errors = ["vastai show instance timed out after 300s"] * 2
    report = world.sweep()
    assert report.ok and [s.result for s in report.swept] == ["destroyed"]
    assert world.clock.sleeps == [10, 20]
    assert "e-harbor-runner instance 101: error: vastai show instance timed out after 300s; " \
        "trying again in 10 s" in world.log()  # fmt: skip


@pytest.mark.unit
def test_an_instance_not_confirmed_gone_stays_recorded_for_the_next_sweep(world: World) -> None:
    world.client.errors = ["no network"] * 3
    report = world.sweep()
    assert not report.ok and [s.result for s in report.swept] == ["failed"]
    assert world.clock.sleeps == [10, 20]  # three tries, then left for the next sweep
    assert world.store.read_state("e-harbor-runner") is not None
    assert world.store.records() == [] and world.watcher.stops == []
    assert "NOT CONFIRMED GONE after 3 tries (no network); still recorded" in world.log()

    sticky = World(world.store, world.settings, FakeClock(), FakeClient(FakeClock()),
                   FakeWatcher(), [])  # fmt: skip
    sticky.client.alive, sticky.client.sticky = {RUNNER, MODEL}, True  # destroy never takes
    assert [s.error for s in sticky.sweep().swept] == [
        "instance 101 still shows after destroy and 60 s"
    ]

    world.client.errors = []  # the next sweep, once the network is back
    assert world.sweep().ok
    assert world.store.read_state("e-harbor-runner") is None


@pytest.mark.unit
def test_sweeping_again_does_nothing(world: World) -> None:
    world.sweep()
    calls, records = len(world.client.calls), len(world.store.records())
    report = world.sweep()
    assert report.ok and report.swept == []
    assert (len(world.client.calls), len(world.store.records())) == (calls, records)
    assert world.out[-1] == (
        "sweep: nothing past its deadline (1 rental(s) recorded, the next deadline "
        "2026-11-03T11:00:00Z)"
    )
    out = len(world.out)
    world.sweep(quiet=True)  # the agent: names the live rental once per boot, nothing else
    assert world.out[out:] == [LIVE_MODEL]
    world.sweep(quiet=True)
    assert len(world.out) == out + 1
    world.boot = "boot-2"  # the Mac restarted: named again
    world.sweep(quiet=True)
    assert world.out[out + 1 :] == [LIVE_MODEL]


LIVE_MODEL = (
    "sweep: e-harbor-model instance 102: within its deadline 2026-11-03T11:00:00Z (phase "
    "running), and no vastgpu is driving it. `vastgpu --project /p resume --stage harbor-model` "
    "carries it on; `vastgpu --project /p down --stage harbor-model` ends it."
)


@pytest.mark.unit
def test_a_live_rental_a_vastgpu_drives_is_not_named(world: World) -> None:
    import fcntl

    world.store.ensure()
    with world.store.lock_path("e-harbor-model").open("a") as held:  # a run-all drives it
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert world.store.driven("e-harbor-model")
        world.sweep()
        assert LIVE_MODEL not in world.out
    assert not world.store.driven("e-harbor-model")  # its process ended: the lock is gone
    world.sweep()
    assert LIVE_MODEL in world.out


@pytest.mark.unit
def test_a_watchdog_that_closed_it_first_leaves_no_second_record(world: World) -> None:
    def deadline_came_first(state: InstanceState) -> None:
        mac_watchdog.close_ledger(
            world.store, state.label, state.instance_id, None, world.clock, "mac watchdog", print
        )

    world.watcher.on_stop = deadline_came_first
    report = world.sweep()
    assert [s.result for s in report.swept] == ["closed by its watchdog"]
    downs = [r for r in world.store.records() if isinstance(r, DownRecord)]
    assert [d.reason for d in downs] == ["mac watchdog"]


@pytest.mark.unit
def test_an_overdue_rental_watched_inside_is_destroyed_too(world: World) -> None:
    world.store.write_state(model_box(deadline_utc=NOW - timedelta(minutes=1)))
    report = world.sweep()
    assert sorted(s.label for s in report.swept) == ["e-harbor-model", "e-harbor-runner"]
    reasons = sorted(r.reason for r in world.store.records() if isinstance(r, DownRecord))
    assert reasons[0] == "sweep: past its deadline 2026-11-03T07:00:00Z (Mac watchdog)"
    assert reasons[1] == "sweep: past its deadline 2026-11-03T08:59:00Z (watchdog inside)"
    assert world.watcher.stops == [4242]  # the model box has no Mac watchdog to stop


@pytest.mark.unit
def test_an_unreadable_state_file_fails_the_sweep_but_not_the_others(world: World) -> None:
    world.store.state_path("broken").write_text("{not json")
    report = world.sweep()
    assert not report.ok and len(report.unreadable) == 1
    assert [s.result for s in report.swept] == ["destroyed"]
    assert "cannot read a state file:" in world.log()


@pytest.mark.unit
def test_a_mac_rental_whose_watchdog_died_is_named_before_its_deadline(world: World) -> None:
    world.store.write_state(rental(deadline_utc=NOW + timedelta(hours=1)))  # not due yet
    world.watcher.alive = False  # this Mac restarted
    world.sweep()
    assert (
        "sweep: e-harbor-runner instance 101: within its deadline 2026-11-03T10:00:00Z (phase "
        "running), and no vastgpu is driving it; its Mac watchdog is not running. `vastgpu "
        "--project /p resume --stage harbor-runner` carries it on; `vastgpu --project /p down "
        "--stage harbor-runner` ends it."
    ) in world.out
    assert world.client.calls == []  # never resumed, never destroyed before its deadline


# the CLI, against the fake vastai ------------------------------------------------------------


def overdue(fake: Fake, **changes: object) -> InstanceState:
    state = rental(INSTANCE_ID, project="p2", stage="kernels", label="p2-kernels", **changes)
    Store(fake.home).write_state(state)
    return state


@pytest.mark.integration
def test_the_sweep_command_destroys_closes_and_bills(fake: Fake) -> None:
    overdue(fake)
    result = fake.invoke("sweep")
    assert result.exit_code == 0, result.output
    assert fake.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in fake.ledger_lines()] == ["down", "cost"]
    assert fake.watcher.stops == [4242]
    assert "sweep: p2-kernels instance 7835610: destroyed" in result.output
    assert not fake.state_file().exists()

    again = fake.invoke("sweep")
    assert again.exit_code == 0
    assert again.output.strip() == "sweep: nothing past its deadline (0 rental(s) recorded)"
    assert len(fake.calls_named("destroy")) == 1
    assert fake.invoke("sweep", "--quiet").output == ""


@pytest.mark.integration
def test_the_sweep_command_exits_1_when_vast_ai_still_shows_it(fake: Fake) -> None:
    overdue(fake)
    fake.scenario(show_after_destroy="synthetic_instance_running.json")
    result = fake.invoke("sweep")
    assert result.exit_code == 1
    assert "NOT CONFIRMED GONE after 3 tries" in result.output
    assert fake.state_file().exists() and fake.ledger_lines() == []


@pytest.mark.integration
@pytest.mark.parametrize("command", ["up", "run-all"])
def test_up_and_run_all_sweep_first(fake: Fake, command: str) -> None:
    old = rental(7835611, project="p9", stage="old", label="p9-old")
    Store(fake.home).write_state(old)
    fake.scenario(
        show_by_id={
            str(INSTANCE_ID): [
                "synthetic_instance_loading.json",
                "synthetic_instance_running.json",
            ],
            "7835611": ["synthetic_instance_runner_running.json"],
        },
        remote_files=["results", "profiles"],
    )
    result = fake.invoke(command, "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5",
                         "--yes")  # fmt: skip
    assert result.exit_code == 0, result.output
    verbs = [c[:3] for c in fake.vastai_calls() if c[0] != "--version"]
    assert verbs[:3] == [
        ["show", "instance", "7835611"],
        ["destroy", "instance", "7835611"],
        ["show", "instance", "7835611"],
    ]  # before the new rental's search
    assert "sweep: p9-old instance 7835611: destroyed" in result.output
    assert fake.calls_named("create")
    assert Store(fake.home).read_state("p9-old") is None


# the sweep agent ---------------------------------------------------------------------------------


@pytest.fixture
def agent(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    assert shutil.which("launchctl") == str(FAKES / "launchctl")  # never the real launchd
    monkeypatch.setenv("VAST_API_KEY", "synthetic-vast-key-canary")  # pragma: allowlist secret
    return fake


def plist_file(fake: Fake) -> Path:
    return fake.root / "user-home" / "Library" / "LaunchAgents" / "local.vastgpu.sweep.plist"


@pytest.mark.integration
def test_install_writes_the_plist_and_loads_it(agent: Fake) -> None:
    result = agent.invoke("sweep-agent", "install")
    assert result.exit_code == 0, result.output
    path = plist_file(agent)
    assert sweep_agent.plist_path() == path
    data = plistlib.loads(path.read_bytes())
    assert data["Label"] == "local.vastgpu.sweep"
    assert data["ProgramArguments"] == [sys.executable, "-P", "-m", "vastgpu.cli", "sweep",
                                        "--quiet"]  # fmt: skip
    assert (data["RunAtLoad"], data["StartInterval"]) == (True, 300)
    log = str(agent.home / "logs" / "sweep-agent.log")
    assert data["StandardOutPath"] == data["StandardErrorPath"] == log
    env = data["EnvironmentVariables"]
    assert env["VASTGPU_HOME"] == str(agent.home)
    assert env["PATH"].split(":")[0] == str(FAKES)  # where vastai is found here
    assert {"/usr/bin", "/bin"} <= set(env["PATH"].split(":"))
    assert "VAST_API_KEY" not in env and b"synthetic-vast-key-canary" not in path.read_bytes()
    uid = os.getuid()
    assert agent.launchctl_calls() == [
        ["print", f"gui/{uid}/local.vastgpu.sweep"],
        ["bootstrap", f"gui/{uid}", str(path)],
    ]
    assert f"installed {path}" in result.output
    assert "vastai's key file is missing or empty" in result.output  # this HOME has none


@pytest.mark.integration
def test_install_again_reloads_status_reports_and_uninstall_removes(agent: Fake) -> None:
    assert agent.invoke("sweep-agent", "install").exit_code == 0
    assert agent.invoke("sweep-agent", "install").exit_code == 0  # unloads, then loads again
    assert [c[0] for c in agent.launchctl_calls()] == [
        "print", "bootstrap", "print", "bootout", "bootstrap",
    ]  # fmt: skip
    status = agent.invoke("sweep-agent", "status").output
    assert "(installed)" in status and "loaded: yes" in status and "last exit code: 0" in status
    removed = agent.invoke("sweep-agent", "uninstall")
    assert removed.output.strip() == f"removed {plist_file(agent)}"
    assert not plist_file(agent).exists()
    assert agent.invoke("sweep-agent", "uninstall").output.strip() == (
        "the sweep agent was not installed"
    )
    status = agent.invoke("sweep-agent", "status").output
    assert "(not installed)" in status and "loaded: no" in status


@pytest.mark.integration
def test_the_agent_needs_launchctl(agent: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = agent.root / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    result = agent.invoke("sweep-agent", "install")
    assert result.exit_code == 1
    assert "no launchctl: the sweep agent is a macOS LaunchAgent" in result.output
    assert not plist_file(agent).exists()


@pytest.mark.e2e
def test_the_agents_command_sweeps_with_launchds_bare_environment(agent: Fake) -> None:
    """The plist's own command and environment, as launchd would start it (plus the fakes'
    variables): it finds vastai on the PATH it was given and destroys an overdue rental."""
    assert agent.invoke("sweep-agent", "install").exit_code == 0
    overdue(agent)
    data = plistlib.loads(plist_file(agent).read_bytes())
    fakes = {k: v for k, v in agent.env.items() if k.startswith("FAKE_")}
    proc = subprocess.run(
        data["ProgramArguments"],
        env={**data["EnvironmentVariables"], **fakes, "HOME": agent.env["HOME"],
             "PYTHONPATH": agent.env["PYTHONPATH"]},
        cwd=data["WorkingDirectory"],
        capture_output=True,
        text=True,
        timeout=120,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "sweep: p2-kernels instance 7835610: destroyed" in proc.stdout
    assert agent.calls_named("destroy") == [DESTROY]
    assert [r["kind"] for r in agent.ledger_lines()] == ["down", "cost"]
    assert "synthetic-vast-key-canary" not in proc.stdout + proc.stderr


@pytest.mark.unit
def test_the_plist_reads_its_xdg_config_home_but_never_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("VAST_API_KEY", "synthetic-vast-key-canary")  # pragma: allowlist secret
    env = sweep_agent.environment(Store(tmp_path / "home"))
    assert env["XDG_CONFIG_HOME"] == str(tmp_path / "config")
    assert set(env) == {"PATH", "VASTGPU_HOME", "XDG_CONFIG_HOME"}
    assert not sweep_agent.key_file_ready()
    key = tmp_path / "config" / "vastai" / "vast_api_key"
    key.parent.mkdir(parents=True)
    key.touch()
    assert not sweep_agent.key_file_ready()  # 0 bytes is not a key
    key.write_text("x")
    assert sweep_agent.key_file_ready()
