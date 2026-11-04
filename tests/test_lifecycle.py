"""push, run, pull and down against the fakes: exact argv, refusals, env, exit codes."""

import json
import re
import tarfile
from pathlib import Path

import pytest

from tests.conftest import INSTANCE_ID, PROJECT_TOML, Fake, git, make_repo
from tests.test_pair import runs

pytestmark = pytest.mark.integration

STAGE = ("--stage", "kernels")


def up(fake: Fake) -> None:
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def pushes(fake: Fake) -> list[str]:
    """The remote commands of the ssh calls that unpacked a pushed archive."""
    return [c[-1] for c in fake.ssh_calls() if "tar -xf - -C" in c[-1]]


def test_push_refuses_dirty_tree(fake: Fake) -> None:
    up(fake)
    (fake.project / "gpu" / "setup.sh").write_text("echo changed\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "uncommitted changes" in result.output and "gpu/setup.sh" in result.output
    assert pushes(fake) == []


def test_push_refuses_untracked_files(fake: Fake) -> None:
    up(fake)
    (fake.project / "notes.txt").write_text("not committed\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "notes.txt" in result.output
    assert pushes(fake) == []


def test_push_streams_the_archive_into_tar_over_ssh(
    fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only tar on the instance: no vastai copy, so no rsync (the first real rental failed at
    push because the CUDA image has none)."""
    received = tmp_path / "received"
    monkeypatch.setenv("FAKE_SSH_RECEIVED", str(received))
    up(fake)
    sha = head(fake.project)
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 0, result.output
    assert fake.calls_named("copy") == []
    assert pushes(fake) == ["mkdir -p /workspace/p2 && tar -xf - -C /workspace/p2"]
    (archive,) = received.iterdir()
    with tarfile.open(archive) as tar:  # uncompressed, the committed tree at the root
        assert set(tar.getnames()) >= {"gpu/vastai.toml", "gpu/setup.sh", ".gitignore"}
    state = json.loads(fake.state_file().read_text())
    assert state["git_commit"] == sha and state["extra_commits"] == {}


def test_a_failed_unpack_reports_the_exit_code_and_stderr(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    up(fake)
    monkeypatch.setenv("FAKE_SSH_EXEC", "1")
    monkeypatch.setenv("FAKE_SSH_REMOTE_PATH", "/nonexistent")  # no tar, no mkdir
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "unpacking into /workspace/p2 on the instance failed: ssh exited 127" in result.output
    assert "command not found" in result.output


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

    assert pushes(fake) == [
        "mkdir -p /workspace/p2 && tar -xf - -C /workspace/p2",
        "mkdir -p /workspace/02-one-kernel-four-ways && tar -xf - -C "
        "/workspace/02-one-kernel-four-ways",
    ]
    state = json.loads(fake.state_file().read_text())
    assert state["extra_commits"] == {"02-one-kernel-four-ways": head(extra)}


def test_push_refuses_dirty_extra_repo_before_copying_anything(fake: Fake) -> None:
    extra = with_extra_repo(fake)
    up(fake)
    (extra / "kernel.py").write_text("x = 2\n")
    result = fake.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "02-one-kernel-four-ways has uncommitted changes" in result.output
    assert pushes(fake) == []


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


def test_run_is_detached_and_its_output_echoed_and_kept(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    up(fake)
    assert fake.invoke("push", *STAGE).exit_code == 0
    monkeypatch.setenv("FAKE_SSH_EXIT", "0")
    result = fake.invoke("run", *STAGE)
    assert result.exit_code == 0
    assert "detached: it goes on if this Mac stops" in result.output
    assert "remote: run done" in result.output
    (log,) = (fake.home / "logs").glob("p2-kernels-*.log")
    assert "remote: run done" in log.read_text()
    ((_, command),) = runs(fake)
    assert command.startswith("export VASTGPU_PROVIDER=vast.ai VASTGPU_INSTANCE_ID=7835610 ")
    assert command.endswith(
        "&& cd /workspace/p2 && ( bash gpu/setup.sh ) && ( bash gpu/run_all.sh )"
    )


def test_pull_copies_each_path_and_warns_on_missing(fake: Fake) -> None:
    fake.scenario(remote_files=["results"])
    up(fake)
    result = fake.invoke("pull", *STAGE)
    assert result.exit_code == 0, result.output
    pulls = [c[-1] for c in fake.ssh_calls() if "tar -cf" in c[-1]]
    assert pulls == [
        "cd /workspace/p2 && tar -cf - -- results",
        "cd /workspace/p2 && tar -cf - -- profiles",
    ]
    assert (fake.project / "results" / "pulled.txt").exists()
    assert (
        "warning: results path 'profiles' did not come back (ssh exited 2: tar: profiles: "
        "Cannot stat: No such file or directory"
    ) in result.output


def test_pull_nested_path_goes_to_parent(fake: Fake) -> None:
    fake.write_toml(PROJECT_TOML.replace('["results", "profiles"]', '["out/results"]'))
    fake.scenario(remote_files=["out/results"])
    up(fake)
    assert fake.invoke("pull", *STAGE).exit_code == 0
    pulls = [c[-1] for c in fake.ssh_calls() if "tar -cf" in c[-1]]
    assert pulls == ["cd /workspace/p2 && tar -cf - -- out/results"]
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
