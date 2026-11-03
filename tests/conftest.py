"""Test harness: fake `vastai` and `ssh` first on PATH, a temp VASTGPU_HOME and a git project."""

import json
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from typer.testing import CliRunner, Result

from vastgpu.cli import app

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
    scenario_path: Path
    env: dict[str, str] = field(default_factory=dict)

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


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Fake]:
    f = Fake(
        root=tmp_path,
        project=tmp_path / "proj",
        home=tmp_path / "vastgpu-home",
        state=tmp_path / "fake-state",
        vastai_log=tmp_path / "vastai-argv.jsonl",
        ssh_log=tmp_path / "ssh-argv.jsonl",
        scenario_path=tmp_path / "scenario.json",
    )
    f.state.mkdir()
    f.scenario()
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
        "VASTGPU_POLL_SECONDS": "0",
        "VASTGPU_BOOT_TIMEOUT_S": "5",
        "VASTGPU_ARM_TIMEOUT_S": "0.3",
        "VASTGPU_DESTROY_TIMEOUT_S": "5",
        "FAKE_VASTAI_LOG": str(f.vastai_log),
        "FAKE_VASTAI_STATE": str(f.state),
        "FAKE_VASTAI_FIXTURES": str(FIXTURES),
        "FAKE_VASTAI_SCENARIO": str(f.scenario_path),
        "FAKE_SSH_LOG": str(f.ssh_log),
    }
    for name in ("VAST_API_KEY", "XDG_CONFIG_HOME", "FAKE_SSH_EXIT", "FAKE_SSH_ARMED"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    f.env = env
    yield f
