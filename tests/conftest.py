"""Test policy (ENGINEERING.md section 12) and the harness: fake `vastai` and `ssh` first on
PATH, a temp VASTGPU_HOME, a git project and a fake clock.

Every test carries exactly one tier marker: unit, integration, e2e or live; `contract` is added
on top. Live tests run only with --live. Network access is blocked in every non-live test, in
this process and in the Python processes tests start (the fakes included: tests/netguard goes
on their PYTHONPATH). In-process commands run on a fake clock, so polling never sleeps.
"""

import json
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from tests.netguard.sitecustomize import GUARDS
from vastgpu import cli
from vastgpu.cli import app
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.records import InstanceState

TIERS = ("unit", "integration", "e2e", "live")
NETGUARD_DIR = Path(__file__).parent / "netguard"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="also run live tests (real vast.ai)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    unmarked = []
    for item in items:
        tiers = [t for t in TIERS if item.get_closest_marker(t)]
        if len(tiers) != 1:
            unmarked.append(f"{item.nodeid}: {tiers or 'none'}")
        if item.get_closest_marker("live") and not config.getoption("--live"):
            item.add_marker(pytest.mark.skip(reason="live test: run with --live"))
    if unmarked:
        raise pytest.UsageError(
            "every test needs exactly one of " + ", ".join(TIERS) + ":\n" + "\n".join(unmarked)
        )


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live"):
        return
    for (owner, name), guard in GUARDS.items():
        monkeypatch.setattr(owner, name, guard)


@dataclass
class FakeClock:
    """Time moves only when the code sleeps, so timeouts and durations are exact."""

    start: datetime = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)
    elapsed: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def now(self) -> datetime:
        return self.start + timedelta(seconds=self.elapsed)

    def monotonic(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.elapsed += seconds


@dataclass
class FakeWatcher:
    """Stands in for the Mac watchdog (watchdog = "mac") in in-process tests: it records what
    it is asked and starts no process. The e2e tests in test_mac_watchdog.py run the real one."""

    pid: int = 4242
    fail: str | None = None  # start raises VastgpuError(fail)
    starts: list[tuple[str, int, datetime]] = field(default_factory=list)
    stops: list[int] = field(default_factory=list)
    on_stop: Callable[[InstanceState], None] | None = None
    alive: bool = True  # what running() answers for a pid it started and did not stop

    def start(self, store: Store, state: InstanceState, deadline: datetime) -> int:
        if self.fail is not None:
            raise VastgpuError(self.fail)
        self.starts.append((state.label, state.instance_id, deadline))
        return self.pid + len(self.starts) - 1

    def running(self, state: InstanceState) -> bool:
        return self.alive and state.watchdog_pid not in (None, *self.stops)

    def stop(self, state: InstanceState) -> bool:
        assert state.watchdog_pid is not None
        self.stops.append(state.watchdog_pid)
        if self.on_stop is not None:
            self.on_stop(state)
        return True


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake_clock = FakeClock()
    monkeypatch.setattr(cli, "CLOCK", fake_clock)
    return fake_clock


TESTS = Path(__file__).parent
FAKES = TESTS / "fakes"
FIXTURES = TESTS / "fixtures"

PROJECT_TOML = """\
project = "p2"
remote_dir = "/workspace/p2"

[[stage]]
name = "kernels"
description = "Four-way kernel comparison"
gpu_names = ["H100_SXM"]
num_gpus = 1
min_gpu_ram_gb = 80
min_cuda = 13.0
disk_gb = 80
image = "nvidia/cuda:13.2.1-devel-ubuntu24.04"
setup = "bash gpu/setup.sh"
run = "bash gpu/run_all.sh"
results = ["results", "profiles"]
max_hours = 3.0
extra_query = ["reliability>0.98", "verified=true", "rentable=true"]
env = { K4_EXAMPLE = "1" }
"""

DEFAULT_SCENARIO: dict[str, Any] = {
    "search": "synthetic_offers_dph_total.json",
    "create": "synthetic_create.json",
    "show": ["synthetic_instance_loading.json", "synthetic_instance_running.json"],
    "show_instances": "synthetic_show_instances.json",
    "remote_files": ["results", "profiles"],
}

INSTANCE_ID = 7835610
# The owner's destroy-only key for VM watchdogs, as a canary: it must reach the VM's ssh stdin
# and nowhere else.
WATCHDOG_KEY = "synthetic-watchdog-key-7f3a9c"  # pragma: allowlist secret (a test value)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
         *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout  # fmt: skip


def make_repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git(path, "init", "-q", "-b", "main")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "init")
    return path


@dataclass
class Fake:
    root: Path
    project: Path
    home: Path
    state: Path
    vastai_log: Path
    ssh_log: Path
    kaggle_log: Path
    kaggle_state: Path
    kaggle_scenario_path: Path
    scenario_path: Path
    clock: FakeClock
    env: dict[str, str] = field(default_factory=dict)
    watcher: FakeWatcher = field(default_factory=FakeWatcher)

    def scenario(self, **changes: Any) -> None:
        data = {**DEFAULT_SCENARIO, **changes}
        self.scenario_path.write_text(json.dumps(data))

    def write_toml(self, text: str) -> None:
        (self.project / "gpu" / "vastai.toml").write_text(text)
        git(self.project, "add", "-A")
        git(self.project, "commit", "-q", "-m", "toml")

    def vastai_calls(self) -> list[list[str]]:
        if not self.vastai_log.exists():
            return []
        return [json.loads(line) for line in self.vastai_log.read_text().splitlines()]

    def ssh_calls(self) -> list[list[str]]:
        if not self.ssh_log.exists():
            return []
        return [json.loads(line) for line in self.ssh_log.read_text().splitlines()]

    def launchctl_calls(self) -> list[list[str]]:
        path = self.root / "launchctl-argv.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def kaggle_calls(self) -> list[list[str]]:
        if not self.kaggle_log.exists():
            return []
        return [json.loads(line) for line in self.kaggle_log.read_text().splitlines()]

    def kaggle_scenario(self, **values: Any) -> None:
        self.kaggle_scenario_path.write_text(json.dumps(values))

    def calls_named(self, verb: str, obj: str | None = None) -> list[list[str]]:
        return [c for c in self.vastai_calls() if c[:1] == [verb] and (obj is None or c[1] == obj)]

    def invoke(self, *args: str) -> Result:
        return CliRunner().invoke(app, ["--project", str(self.project), *args])

    def ledger_lines(self) -> list[dict[str, Any]]:
        path = self.home / "ledger.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def state_file(self, label: str = "p2-kernels") -> Path:
        return self.home / "instances" / f"{label}.json"

    def watchdog_key(self, text: str = WATCHDOG_KEY + "\n", mode: int = 0o600) -> Path:
        path = self.home / "watchdog_api_key"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(mode)
        return path


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> Iterator[Fake]:
    f = Fake(
        root=tmp_path,
        project=tmp_path / "proj",
        home=tmp_path / "vastgpu-home",
        state=tmp_path / "fake-state",
        vastai_log=tmp_path / "vastai-argv.jsonl",
        ssh_log=tmp_path / "ssh-argv.jsonl",
        kaggle_log=tmp_path / "kaggle-argv.jsonl",
        kaggle_state=tmp_path / "fake-kaggle",
        kaggle_scenario_path=tmp_path / "kaggle-scenario.json",
        scenario_path=tmp_path / "scenario.json",
        clock=clock,
    )
    monkeypatch.setattr(cli, "WATCHER", f.watcher)  # no in-process test starts a real one
    f.state.mkdir()
    f.kaggle_state.mkdir()
    f.scenario()
    f.kaggle_scenario()
    make_repo(
        f.project,
        {
            "gpu/vastai.toml": PROJECT_TOML,
            "gpu/setup.sh": "echo setup\n",
            "gpu/run_all.sh": "echo run\n",
            ".gitignore": "results/\nprofiles/\n",
        },
    )
    env = {
        "PATH": f"{FAKES}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "user-home"),
        "VASTGPU_HOME": str(f.home),
        "PYTHONPATH": str(NETGUARD_DIR),
        # Fake-clock seconds: three polls to arm, six to boot or to disappear after destroy.
        "VASTGPU_POLL_SECONDS": "10",
        "VASTGPU_BOOT_TIMEOUT_S": "60",
        "VASTGPU_ARM_TIMEOUT_S": "30",
        "VASTGPU_DESTROY_TIMEOUT_S": "60",
        "VASTGPU_RUN_POLL_SECONDS": "30",
        "VASTGPU_VM_BOOT_TIMEOUT_S": "120",
        "VASTGPU_VM_ARM_TIMEOUT_S": "90",
        "VASTGPU_INVOICE_WAIT_S": "30",
        "FAKE_VASTAI_LOG": str(f.vastai_log),
        "FAKE_VASTAI_STATE": str(f.state),
        "FAKE_VASTAI_FIXTURES": str(FIXTURES),
        "FAKE_VASTAI_SCENARIO": str(f.scenario_path),
        "FAKE_SSH_LOG": str(f.ssh_log),
        "FAKE_KAGGLE_LOG": str(f.kaggle_log),
        "FAKE_KAGGLE_STATE": str(f.kaggle_state),
        "FAKE_KAGGLE_SCENARIO": str(f.kaggle_scenario_path),
        "FAKE_LAUNCHCTL_LOG": str(f.root / "launchctl-argv.jsonl"),
        "FAKE_LAUNCHCTL_STATE": str(f.root / "fake-launchd"),
        "VASTGPU_KAGGLE_POLL_SECONDS": "60",
        "VASTGPU_KAGGLE_DATASET_TIMEOUT_S": "600",
        "VASTGPU_KAGGLE_QUEUE_TIMEOUT_S": "600",
    }
    for name in (
        "VAST_API_KEY",
        "XDG_CONFIG_HOME",
        "FAKE_SSH_EXIT",
        "FAKE_SSH_ARMED",
        "VASTGPU_KAGGLE_USER",
        "FAKE_KAGGLE_RUN_SCRIPT",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    f.env = env
    yield f
