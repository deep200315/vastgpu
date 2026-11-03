"""push, run, pull and down against the fakes: exact argv, refusals, env, exit codes."""

import json
import re
from pathlib import Path

import pytest

from tests.conftest import INSTANCE_ID, PROJECT_TOML, Fake, git, make_repo

pytestmark = pytest.mark.integration

STAGE = ("--stage", "kernels")


def up(fake: Fake) -> None:
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def test_push_refuses_dirty_tree(fake: Fake) -> None:
    up(fake)
    (fake.project / "gpu" / "setup.sh").write_text("echo changed\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "uncommitted changes" in result.output and "gpu/setup.sh" in result.output
    assert fake.calls_named("copy") == []


def test_push_refuses_untracked_files(fake: Fake) -> None:
    up(fake)
    (fake.project / "notes.txt").write_text("not committed\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "notes.txt" in result.output
    assert fake.calls_named("copy") == []


def test_push_copies_archive_and_unpacks(fake: Fake) -> None:
    up(fake)
    sha = head(fake.project)
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 0, result.output

    (copy,) = fake.calls_named("copy")
    file = f"vastgpu-p2-{sha[:12]}.tar.gz"
    assert copy[0] == "copy"
    assert re.fullmatch(rf"local:{re.escape(str(fake.home))}/tmp/[^/]+/{file}", copy[1])
    assert copy[2:] == [f"C.{INSTANCE_ID}:/workspace/{file}", "--raw"]

    unpack = fake.ssh_calls()[-1][-1]
    assert unpack == (
        f"mkdir -p /workspace/p2 && tar -xzf /workspace/{file} -C /workspace/p2 "
        f"&& rm -f /workspace/{file}"
    )
    state = json.loads(fake.state_file().read_text())
    assert state["git_commit"] == sha and state["extra_commits"] == {}


def with_extra_repo(fake: Fake) -> Path:
    extra = make_repo(fake.root / "02-one-kernel-four-ways", {"kernel.py": "x = 1\n"})
    fake.write_toml(
        PROJECT_TOML
        + '\n[[extra_repo]]\npath = "../02-one-kernel-four-ways"\n'
        + 'remote_dir = "/workspace/02-one-kernel-four-ways"\n'
    )
    return extra


def test_push_ships_extra_repos(fake: Fake) -> None:
    extra = with_extra_repo(fake)
    up(fake)
    assert fake.invoke("push", *STAGE).exit_code == 0

    copies = fake.calls_named("copy")
    extra_file = f"vastgpu-02-one-kernel-four-ways-{head(extra)[:12]}.tar.gz"
    assert [c[2] for c in copies] == [
        f"C.{INSTANCE_ID}:/workspace/vastgpu-p2-{head(fake.project)[:12]}.tar.gz",
        f"C.{INSTANCE_ID}:/workspace/{extra_file}",
    ]
    assert (
        f"-C /workspace/02-one-kernel-four-ways && rm -f /workspace/{extra_file}"
        in (fake.ssh_calls()[-1][-1])
    )
    state = json.loads(fake.state_file().read_text())
    assert state["extra_commits"] == {"02-one-kernel-four-ways": head(extra)}


def test_push_refuses_dirty_extra_repo_before_copying_anything(fake: Fake) -> None:
    extra = with_extra_repo(fake)
    up(fake)
    (extra / "kernel.py").write_text("x = 2\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "02-one-kernel-four-ways has uncommitted changes" in result.output
    assert fake.calls_named("copy") == []


def test_run_refuses_before_push(fake: Fake) -> None:
    up(fake)
    result = fake.invoke("run", *STAGE)
    assert result.exit_code == 1
    assert "run push first" in result.output


def test_run_exports_env_and_returns_remote_exit_code(
    fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fake ssh runs the remote command locally, so the exports are real shell exports."""
    remote_dir = tmp_path / "remote"
    (remote_dir / "gpu").mkdir(parents=True)
    extra = make_repo(fake.root / "02-one-kernel-four-ways", {"kernel.py": "x = 1\n"})
    toml = (
        PROJECT_TOML.replace('remote_dir = "/workspace/p2"', f'remote_dir = "{remote_dir}"')
        .replace('setup = "bash gpu/setup.sh"', 'setup = "echo setup-ran > setup.txt"')
        .replace('run = "bash gpu/run_all.sh"', 'run = "env > env.txt; exit 3"')
        .replace(
            'env = { K4_EXAMPLE = "1" }',
            'env = { K4_EXAMPLE = "1", COST = "{dph}", '
            'SOURCE = "vast.ai instance {instance_id} offer {offer_id} {label} {git_commit} '
            '{date} it\'s $HOME", RAN = "{image} on {gpu_name}" }',
        )
    )
    fake.write_toml(
        toml + '\n[[extra_repo]]\npath = "../02-one-kernel-four-ways"\n'
        'remote_dir = "/workspace/02-one-kernel-four-ways"\n'
    )
    up(fake)
    assert fake.invoke("push", *STAGE).exit_code == 0
    monkeypatch.setenv("FAKE_SSH_EXEC", "1")
    result = fake.invoke("run", *STAGE)
    assert result.exit_code == 3, result.output
    assert "remote exit code 3" in result.output

    assert (remote_dir / "setup.txt").read_text() == "setup-ran\n"
    lines = (remote_dir / "env.txt").read_text().splitlines()
    env = dict(line.split("=", 1) for line in lines if "=" in line)
    sha = head(fake.project)
    assert env["VASTGPU_PROVIDER"] == "vast.ai"
    assert env["VASTGPU_INSTANCE_ID"] == str(INSTANCE_ID)
    assert env["VASTGPU_OFFER_ID"] == "1001"
    assert env["VASTGPU_LABEL"] == "p2-kernels"
    assert env["VASTGPU_DPH"] == "2.1"
    assert env["VASTGPU_GIT_COMMIT"] == sha
    assert env["VASTGPU_EXTRA_COMMITS"] == f"02-one-kernel-four-ways={head(extra)}"
    assert env["VASTGPU_IMAGE"] == "nvidia/cuda:13.2.1-devel-ubuntu24.04"
    assert (env["VASTGPU_GPU_NAME"], env["VASTGPU_NUM_GPUS"]) == ("H100 SXM", "1")
    assert env["RAN"] == "nvidia/cuda:13.2.1-devel-ubuntu24.04 on H100 SXM"
    assert env["K4_EXAMPLE"] == "1"
    assert env["COST"] == "2.1"
    assert re.fullmatch(
        rf"vast\.ai instance {INSTANCE_ID} offer 1001 p2-kernels {sha} "
        r"\d{4}-\d{2}-\d{2} it's \$HOME",
        env["SOURCE"],
    )

    (log,) = (fake.home / "logs").glob("p2-kernels-*.log")
    assert log.exists()
    ssh = fake.ssh_calls()[-1]
    assert "StrictHostKeyChecking=accept-new" in ssh


def test_run_streams_and_tees_output(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    up(fake)
    assert fake.invoke("push", *STAGE).exit_code == 0
    monkeypatch.setenv("FAKE_SSH_EXIT", "0")
    result = fake.invoke("run", *STAGE)
    assert result.exit_code == 0
    assert "remote: run done" in result.output
    (log,) = (fake.home / "logs").glob("p2-kernels-*.log")
    assert "remote: run done" in log.read_text()
    command = fake.ssh_calls()[-1][-1]
    assert command.startswith("export VASTGPU_PROVIDER=vast.ai VASTGPU_INSTANCE_ID=7835610 ")
    assert command.endswith(
        "&& cd /workspace/p2 && ( bash gpu/setup.sh ) && ( bash gpu/run_all.sh )"
    )


def test_pull_copies_each_path_and_warns_on_missing(fake: Fake) -> None:
    fake.scenario(remote_files=["results"])
    up(fake)
    result = fake.invoke("pull", *STAGE)
    assert result.exit_code == 0, result.output
    assert fake.calls_named("copy") == [
        ["copy", f"C.{INSTANCE_ID}:/workspace/p2/results", f"local:{fake.project}", "--raw"],
        ["copy", f"C.{INSTANCE_ID}:/workspace/p2/profiles", f"local:{fake.project}", "--raw"],
    ]
    assert (fake.project / "results" / "pulled.txt").exists()
    assert "warning: results path 'profiles' did not come back" in result.output


def test_pull_nested_path_goes_to_parent(fake: Fake) -> None:
    fake.write_toml(PROJECT_TOML.replace('["results", "profiles"]', '["out/results"]'))
    fake.scenario(remote_files=["out/results"])
    up(fake)
    assert fake.invoke("pull", *STAGE).exit_code == 0
    (copy,) = fake.calls_named("copy")
    assert copy[1:3] == [
        f"C.{INSTANCE_ID}:/workspace/p2/out/results",
        f"local:{fake.project / 'out'}",
    ]
    assert (fake.project / "out" / "results" / "pulled.txt").exists()


def test_down_destroys_verifies_and_closes_ledger(fake: Fake) -> None:
    up(fake)
    result = fake.invoke("down", *STAGE)
    assert result.exit_code == 0, result.output
    assert fake.calls_named("destroy") == [["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]]
    shows_after = fake.calls_named("show", "instance")[-1]
    assert shows_after == ["show", "instance", str(INSTANCE_ID), "--raw"]
    assert not fake.state_file().exists()
    up_rec, down_rec = fake.ledger_lines()
    assert down_rec["kind"] == "down" and down_rec["dph"] == 2.1
    # Fake clock: created at 09:00:00, running after one 10 s poll, gone right after destroy.
    assert (up_rec["started_at"], down_rec["started_at"]) == ("2026-11-03T09:00:00Z",) * 2
    assert down_rec["ended_at"] == "2026-11-03T09:00:10Z"
    assert down_rec["hours"] == pytest.approx(10 / 3600)
    assert down_rec["cost"] == pytest.approx(2.1 * 10 / 3600)
    assert "ledger: p2-kernels instance 7835610 $2.1000/h" in result.output


def test_down_treats_not_found_as_destroyed(fake: Fake) -> None:
    up(fake)
    # vastai --raw reports a 404 as an error object on stderr (cli/main.py:54-64).
    fake.scenario(
        stderr={
            "destroy instance": "synthetic_error_404.json",
            "show instance": "synthetic_error_404.json",
        }
    )
    result = fake.invoke("down", *STAGE)
    assert result.exit_code == 0, result.output
    assert not fake.state_file().exists()
    assert [r["kind"] for r in fake.ledger_lines()] == ["up", "down"]


def test_down_keeps_state_when_destroy_fails(fake: Fake) -> None:
    up(fake)
    fake.scenario(stderr={"destroy instance": "synthetic_error_401.json"})
    result = fake.invoke("down", *STAGE)
    assert result.exit_code == 1
    assert "HTTP 401" in result.output
    assert fake.state_file().exists()
    assert [r["kind"] for r in fake.ledger_lines()] == ["up"]


def test_down_without_state(fake: Fake) -> None:
    result = fake.invoke("down", *STAGE)
    assert result.exit_code == 1
    assert "no instance recorded for p2-kernels" in result.output
