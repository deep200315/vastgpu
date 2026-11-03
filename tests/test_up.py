"""`up`: refusals, the exact create command, price read-back, the watchdog, cleanup on failure."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.conftest import INSTANCE_ID, Fake
from vastgpu.core import watchdog

UP = ("up", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5")


def test_refuses_without_yes_and_shows_estimate(fake: Fake) -> None:
    result = fake.invoke(*UP, "--max-hours", "2")
    assert result.exit_code == 1
    assert "refusing to rent without --yes" in result.output
    assert "$2.1000/h x 2 h = $4.20" in result.output
    assert "the most this rental can cost before the watchdog" in result.output
    assert fake.calls_named("create") == []
    assert not fake.state_file().exists()


def test_refuses_offer_above_max_dph(fake: Fake) -> None:
    result = fake.invoke("up", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.0", "--yes")
    assert result.exit_code == 1
    assert "above --max-dph" in result.output
    assert fake.calls_named("create") == []


def test_rechecks_offer_with_the_stage_query(fake: Fake) -> None:
    fake.invoke(*UP)
    (search,) = fake.calls_named("search", "offers")
    assert search[2].endswith(" id=1001")
    assert "gpu_ram>=80" in search[2] and "gpu_name" not in search[2]
    assert search[3:] == ["-o", "dph", "--limit", "5", "--storage", "80", "--raw"]


def test_refuses_vanished_offer(fake: Fake) -> None:
    result = fake.invoke("up", "--stage", "kernels", "--offer", "4242", "--max-dph", "9", "--yes")
    assert result.exit_code == 1
    assert "offer 4242 is gone" in result.output
    assert fake.calls_named("create") == []


def test_refuses_max_hours_above_stage(fake: Fake) -> None:
    result = fake.invoke(*UP, "--max-hours", "3.5", "--yes")
    assert result.exit_code == 1
    assert "above stage kernels's max_hours 3" in result.output
    assert fake.vastai_calls() == []


def test_refuses_when_state_file_exists(fake: Fake) -> None:
    assert fake.invoke(*UP, "--yes").exit_code == 0
    result = fake.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "it may still be running" in result.output
    assert "down --stage kernels" in result.output
    assert len(fake.calls_named("create")) == 1


def test_up_happy_path(fake: Fake) -> None:
    result = fake.invoke(*UP, "--max-hours", "1.5", "--yes")
    assert result.exit_code == 0, result.output

    (create,) = fake.calls_named("create", "instance")
    onstart = str(fake.home / "tmp" / "onstart-p2-kernels.sh")
    assert create == [
        "create", "instance", "1001",
        "--image", "nvidia/cuda:13.2.1-devel-ubuntu24.04",
        "--disk", "80",
        "--ssh", "--direct",
        "--label", "p2-kernels",
        "--cancel-unavail",
        "--onstart", onstart,
        "--raw",
    ]  # fmt: skip

    state = json.loads(fake.state_file().read_text())
    assert (state["instance_id"], state["offer_id"], state["dph"]) == (INSTANCE_ID, 1001, 2.1)
    assert state["max_hours"] == 1.5
    (up,) = fake.ledger_lines()
    assert (up["kind"], up["dph"], up["instance_id"]) == ("up", 2.1, INSTANCE_ID)
    rented = ("nvidia/cuda:13.2.1-devel-ubuntu24.04", "H100 SXM", 1)
    assert (up["image"], up["gpu_name"], up["num_gpus"]) == rented
    assert (state["image"], state["gpu_name"], state["num_gpus"]) == rented
    assert fake.calls_named("destroy") == []

    (probe,) = fake.ssh_calls()
    assert probe[:4] == ["-p", "2222", "-o", "StrictHostKeyChecking=accept-new"]
    assert probe[-2] == "root@127.0.0.1"
    assert probe[-1] == watchdog.armed_probe(1.5)
    assert "sleep_seconds=5400$" in probe[-1]


def test_instance_with_doc_field_names(fake: Fake) -> None:
    fake.scenario(
        show=[
            "synthetic_instance_provisioning_doc_names.json",
            "synthetic_instance_running_doc_names.json",
        ]
    )
    assert fake.invoke(*UP, "--yes").exit_code == 0
    assert json.loads(fake.state_file().read_text())["dph"] == 2.1


def assert_destroyed_and_closed(fake: Fake) -> None:
    assert fake.calls_named("destroy", "instance") == [
        ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]
    ]
    assert not fake.state_file().exists()
    kinds = [r["kind"] for r in fake.ledger_lines()]
    assert kinds == ["up", "down"]


def test_real_dph_above_max_destroys_at_once(fake: Fake) -> None:
    fake.scenario(show=["synthetic_instance_expensive.json"])
    result = fake.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "real dph $9.5000/h is above --max-dph $2.5000/h" in result.output
    assert_destroyed_and_closed(fake)
    assert fake.ssh_calls() == []  # destroyed before waiting for anything else
    down = fake.ledger_lines()[1]
    assert down["dph"] == 9.5 and down["reason"].startswith("up failed")


def test_not_armed_in_time_destroys(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SSH_ARMED", "1")
    result = fake.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "watchdog not armed" in result.output
    assert len(fake.ssh_calls()) >= 1
    assert_destroyed_and_closed(fake)


def test_status_that_never_runs_destroys(fake: Fake) -> None:
    fake.scenario(show=["synthetic_instance_loading.json", "synthetic_instance_exited.json"])
    result = fake.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "'exited'" in result.output
    assert_destroyed_and_closed(fake)


def test_create_without_new_contract_is_refused(fake: Fake) -> None:
    fake.scenario(create="synthetic_create_no_contract.json")
    result = fake.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "new_contract" in result.output
    assert "may still have gone through" in result.output
    assert not fake.state_file().exists()


def test_watchdog_contents() -> None:
    script = watchdog.render("p2-kernels", 1.5)
    assert len(script) <= watchdog.ONSTART_LIMIT
    assert "sleep 5400\n" in script and "+ 5400 ))" in script
    assert 'VAST_API_KEY="$CONTAINER_API_KEY" "$CLI" destroy instance "$CONTAINER_ID" -y --raw' in (
        script
    )
    assert "${CONTAINER_ID:-}" in script and "${CONTAINER_API_KEY:-}" in script
    assert '"vastai==1.10.0"' in script
    assert ">> /var/log/vastgpu-watchdog.log" in script
    assert "echo $CONTAINER_API_KEY" not in script and "${CONTAINER_API_KEY}" not in script


def test_watchdog_runs_destroy_after_deadline(tmp_path: Path) -> None:
    """Run the watchdog body locally with paths redirected and a fake in-container vastai."""
    script = watchdog.render("p2-kernels", 1 / 3600)  # one second
    body = script.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    cli = tmp_path / "vastai"
    calls = tmp_path / "calls.txt"
    cli.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = --version ]; then echo 1.10.0; exit 0; fi\n'
        f'echo "key=$VAST_API_KEY args=$*" >> {calls}\n'
        "kill $PPID\n"  # a real destroy ends the container, and the loop with it
    )
    cli.chmod(0o755)
    body = body.replace("/opt/vastgpu-cli/bin/vastai", str(cli))
    env = {**os.environ, "CONTAINER_ID": "7835610", "CONTAINER_API_KEY": "synthetic-key-123"}
    proc = subprocess.run(
        ["bash", "-c", body], env=env, capture_output=True, text=True, timeout=20, check=False
    )
    assert "vastgpu-watchdog armed instance=7835610" in proc.stdout
    assert "sleep_seconds=1" in proc.stdout
    assert "synthetic-key-123" not in proc.stdout + proc.stderr
    assert calls.read_text() == "key=synthetic-key-123 args=destroy instance 7835610 -y --raw\n"


@pytest.mark.parametrize("missing", ["CONTAINER_ID", "CONTAINER_API_KEY"])
def test_watchdog_refuses_to_arm_without_container_vars(missing: str) -> None:
    body = watchdog.render("p2-kernels", 1.0).split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    env = {**os.environ, "CONTAINER_ID": "1", "CONTAINER_API_KEY": "k"}
    del env[missing]
    proc = subprocess.run(
        ["bash", "-c", body], env=env, capture_output=True, text=True, timeout=20, check=False
    )
    assert proc.returncode == 1
    assert "NOT ARMED" in proc.stdout and " armed " not in proc.stdout
