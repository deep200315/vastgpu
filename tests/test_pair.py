"""Paired stages: two instances rented as one, a throwaway key, a tunnel from runner to model,
pull from both, and both destroyed on every exit path, within one cost cap."""

import json
import os
import signal
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import INSTANCE_ID, PROJECT_TOML, WATCHDOG_KEY, Fake
from tests.test_run_all import _running
from vastgpu.core import remote_run
from vastgpu.core.pair import PREFLIGHT_TRIES, pair_env, preflight_command, tunnel_commands
from vastgpu.core.project import get_stage
from vastgpu.core.store import Store
from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.project import PairStage, ProjectConfig
from vastgpu.schemas.records import InstanceState

MODEL, RUNNER = INSTANCE_ID, 7835611
# The first line ssh-keygen writes; no key material.
KEY_HEADER = b"-----BEGIN OPENSSH PRIVATE KEY-----"  # pragma: allowlist secret
PAIR_TOML = """\
project = "p2"
remote_dir = "/workspace/p2"

[[stage]]
name = "model"
description = "vLLM on the box's own 127.0.0.1:8000"
gpu_names = ["H100_SXM"]
num_gpus = 1
min_gpu_ram_gb = 80
min_cuda = 13.0
disk_gb = 80
image = "vllm/vllm-openai:v0.32.0"
setup = "true"
run = "bash gpu/serve.sh"
results = ["logs/model"]
max_hours = 2.0

[[stage]]
name = "runner"
description = "the long job, in a VM"
gpu_names = ["RTX_6000Ada"]
num_gpus = 1
min_gpu_ram_gb = 40
min_cuda = 13.0
disk_gb = 150
image = "docker.io/vastai/kvm:ubuntu_terminal"
vm = true
setup = "bash gpu/setup.sh"
run = "bash gpu/run_all.sh"
results = ["results", "runs"]
max_hours = 2.0
extra_query = ["cpu_cores_effective>=16"]

[[stage]]
name = "tbench"
description = "model and runner together"
pair = { model = "model", runner = "runner", port = 8000 }
"""
SCENARIO: dict[str, Any] = {
    "search_by_gpu": {
        "H100_SXM": "synthetic_offers_dph_total.json",
        "RTX_6000Ada": "synthetic_offers_vm.json",
    },
    "creates": ["synthetic_create.json", "synthetic_create_runner.json"],
    "show_by_id": {
        str(MODEL): ["synthetic_instance_loading.json", "synthetic_instance_running.json"],
        str(RUNNER): ["synthetic_instance_runner_running.json"],
    },
    "ssh_url_by_id": {
        str(MODEL): "ssh://root@ssh2281.vast.ai:10882",
        str(RUNNER): "ssh://root@ssh5.vast.ai:20001",
    },
    "remote_files_by_id": {str(MODEL): ["logs/model"], str(RUNNER): ["results", "runs"]},
    "deadline_by_id": {str(MODEL): "2026-11-03T11:00:00Z", str(RUNNER): "2026-11-03T11:20:00Z"},
}
# Ceiling: 2.5 x 1.5 + 1.0 x 1.5 = $5.25.
RUN_ALL = (
    "run-all", "--stage", "tbench", "--cheapest", "--model-max-dph", "2.5",
    "--runner-max-dph", "1.0", "--max-hours", "1.5", "--max-cost", "6",
)  # fmt: skip


@pytest.fixture
def pair(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(PAIR_TOML)
    fake.scenario(**SCENARIO)
    fake.watchdog_key()  # the runner is a VM
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    return fake


def destroyed(fake: Fake) -> list[int]:
    return [int(c[2]) for c in fake.calls_named("destroy")]


def runs(fake: Fake) -> list[tuple[str, str]]:
    """(instance, command) of every stage run started (detached), in order."""
    return [
        (Path(next(a for a in c if a.startswith("UserKnownHostsFile="))).name, started[1])
        for c in fake.ssh_calls()
        if (started := remote_run.launched(c[-1])) is not None
    ]


def files(fake: Fake, instance: int) -> dict[str, bytes]:
    folder = fake.root / "remote-files" / str(instance)
    return {p.name: p.read_bytes() for p in folder.iterdir()} if folder.exists() else {}


def config(**pair: object) -> dict[str, Any]:
    data = tomllib.loads(PAIR_TOML)
    data["stage"][2]["pair"].update(pair)
    return data


@pytest.mark.unit
def test_a_pair_names_two_vast_stages_with_separate_results() -> None:
    cfg = ProjectConfig.model_validate(tomllib.loads(PAIR_TOML))
    stage = cfg.stage("tbench")
    assert isinstance(stage, PairStage)  # `pair = {...}` alone makes it a paired stage
    assert (stage.pair.model, stage.pair.runner, stage.pair.port) == ("model", "runner", 8000)
    with pytest.raises(VastgpuError, match="use run-all or down on it"):
        get_stage(cfg, "tbench")
    bad_pairs: list[tuple[dict[str, object], str]] = [
        ({"runner": "model"}, "must be two stages"),
        ({"runner": "nope"}, "'nope' must name a vast.ai stage"),
        ({"model": "tbench"}, "'tbench' must name a vast.ai stage"),
        ({"port": 0}, "greater than or equal to 1"),
    ]
    for bad, message in bad_pairs:
        with pytest.raises(ValueError, match=message):
            ProjectConfig.model_validate(config(**bad))
    shared = tomllib.loads(PAIR_TOML.replace('results = ["logs/model"]', 'results = ["runs"]'))
    with pytest.raises(ValueError, match=r"both sides list results \['runs'\]"):
        ProjectConfig.model_validate(shared)
    assert ProjectConfig.model_validate(tomllib.loads(PROJECT_TOML)).stage("kernels").backend == (
        "vast"
    )


@pytest.mark.unit
def test_the_tunnel_trusts_only_the_recorded_host_key_and_the_throwaway_key() -> None:
    up, down = tunnel_commands("ssh2281.vast.ai", 10882, 8000)
    assert "-L 127.0.0.1:8000:127.0.0.1:8000 root@ssh2281.vast.ai" in up
    for option in (
        '-i "$HOME/.vastgpu-pair"/id_ed25519',
        "-p 10882",
        "-o IdentitiesOnly=yes",
        "-o StrictHostKeyChecking=yes",
        '-o UserKnownHostsFile="$HOME/.vastgpu-pair"/known_hosts',
        "-o ExitOnForwardFailure=yes",
    ):
        assert option in up
    assert "accept-new" not in up
    assert down.startswith('ssh -S "$HOME/.vastgpu-pair"/tunnel.ctl -O exit root@ssh2281')


@pytest.mark.integration
def test_the_tunnel_wraps_the_run_and_keeps_its_exit_code(fake: Fake) -> None:
    """The same shell rental.run builds around the runner's run, executed with the fake ssh."""
    up, down = tunnel_commands("ssh2281.vast.ai", 10882, 8000)
    script = f"{up} && {{ ( echo running; exit 3 ); code=$?; {down}; exit $code; }}"
    env = {**os.environ, "HOME": str(fake.root)}
    proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 3
    assert "tunnel up: 127.0.0.1:8000" in proc.stdout
    assert "running" in proc.stdout
    opened, closed = fake.ssh_calls()
    assert opened[:3] == ["-f", "-N", "-M"]
    assert closed[-3:] == ["-O", "exit", "root@ssh2281.vast.ai"]

    fake.scenario(tunnel_fails=True)
    proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 255
    assert "running" not in proc.stdout  # no tunnel, no run
    assert "Permission denied (publickey)" in proc.stderr


@pytest.mark.unit
def test_each_side_sees_its_partner_the_total_price_and_the_earlier_deadline() -> None:
    stage = ProjectConfig.model_validate(tomllib.loads(PAIR_TOML)).stage("tbench")
    assert isinstance(stage, PairStage)
    base: dict[str, Any] = {
        "project": "p2",
        "project_dir": "/p",
        "offer_id": 1,
        "started_at": datetime(2026, 11, 3, 9, tzinfo=UTC),
        "max_dph": 3.0,
        "max_hours": 2.0,
        "pair": "p2-tbench",
    }
    model = InstanceState(
        **base, stage="model", label="p2-model", instance_id=MODEL, dph=2.1,
        gpu_name="H100 SXM", deadline_utc=datetime(2026, 11, 3, 11, tzinfo=UTC),
    )  # fmt: skip
    runner = InstanceState(
        **base, stage="runner", label="p2-runner", instance_id=RUNNER, dph=0.9,
        deadline_utc=datetime(2026, 11, 3, 11, 20, tzinfo=UTC),
    )  # fmt: skip
    env = pair_env(stage, "p2-tbench", runner, model)
    assert env == {
        "VASTGPU_PAIR": "p2-tbench",
        "VASTGPU_PAIR_ROLE": "runner",
        "VASTGPU_PAIR_PORT": "8000",
        "VASTGPU_PAIR_DPH": "3.0",
        "VASTGPU_PAIR_DEADLINE_UTC": "2026-11-03T11:00:00Z",
        "VASTGPU_PEER_INSTANCE_ID": str(MODEL),
        "VASTGPU_PEER_LABEL": "p2-model",
        "VASTGPU_PEER_DPH": "2.1",
        "VASTGPU_PEER_GPU_NAME": "H100 SXM",
        "VASTGPU_PEER_DEADLINE_UTC": "2026-11-03T11:00:00Z",
    }
    unknown = pair_env(stage, "p2-tbench", model, runner.model_copy(update={"deadline_utc": None}))
    assert unknown["VASTGPU_PAIR_ROLE"] == "model"
    assert unknown["VASTGPU_PAIR_DEADLINE_UTC"] == ""


@pytest.mark.integration
def test_happy_path(pair: Fake) -> None:
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "pair cost ceiling: $3.75 (model, $2.5000/h x 1.5 h) + $1.50 (runner" in out

    # Both are created before either is waited for, so they boot together.
    verbs = [" ".join(c[:2]) for c in pair.vastai_calls() if c[:2] != ["search", "offers"]]
    assert verbs[:3] == ["create instance", "create instance", "show instance"]
    creates = pair.calls_named("create", "instance")
    assert [c[2] for c in creates] == ["1001", "2001"]  # each side's cheapest fitting offer

    # The throwaway key: public half on the model box, private half on the runner only.
    model_files, runner_files = files(pair, MODEL), files(pair, RUNNER)
    assert set(model_files) == {"authorized_keys"}
    assert model_files["authorized_keys"].startswith(b"ssh-ed25519 ")
    assert b"vastgpu-pair p2-tbench" in model_files["authorized_keys"]
    # The runner is a VM: it also got its watchdog's instance id and destroy-only key.
    assert set(runner_files) == {"id_ed25519", "known_hosts", "instance_id", "api_key"}
    assert (runner_files["instance_id"], runner_files["api_key"]) == (
        str(RUNNER).encode(),
        WATCHDOG_KEY.encode(),
    )
    assert runner_files["id_ed25519"].startswith(KEY_HEADER)
    assert runner_files["known_hosts"] == (pair.home / "known_hosts" / str(MODEL)).read_bytes()
    assert runner_files["known_hosts"].startswith(b"[ssh2281.vast.ai]:10882 ssh-ed25519")
    assert not any("PRIVATE KEY" in arg for call in pair.ssh_calls() for arg in call)
    assert list((pair.home / "tmp").glob("pair-*")) == []  # deleted here

    # The model runs first; the runner's run is wrapped in the tunnel to the model box.
    (m, model_cmd), (r, runner_cmd) = runs(pair)
    assert (int(m), int(r)) == (MODEL, RUNNER)
    for key, value in [
        ("VASTGPU_PAIR_ROLE", "model"),
        ("VASTGPU_PEER_INSTANCE_ID", str(RUNNER)),
        ("VASTGPU_PAIR_DPH", "3.0"),
        ("VASTGPU_PAIR_DEADLINE_UTC", "2026-11-03T11:00:00Z"),
        ("VASTGPU_DEADLINE_UTC", "2026-11-03T11:00:00Z"),
    ]:
        assert f"{key}={value}" in model_cmd
    assert "ssh -f -N" not in model_cmd
    assert "VASTGPU_PAIR_ROLE=runner" in runner_cmd
    assert "VASTGPU_PEER_DPH=2.1" in runner_cmd
    assert "VASTGPU_DEADLINE_UTC=2026-11-03T11:20:00Z" in runner_cmd
    up, down = tunnel_commands("ssh2281.vast.ai", 10882, 8000)
    assert f"{up} && {{ ( bash gpu/run_all.sh ); code=$?; {down}; exit $code; }}" in runner_cmd

    # Results from both, then both destroyed and in the ledger as one pair.
    for path in ("results", "runs", "logs/model"):
        assert (pair.project / path / "pulled.txt").exists()
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    lines = pair.ledger_lines()
    assert [(r["kind"], r["instance_id"]) for r in lines if r["kind"] == "up"] == [
        ("up", MODEL),
        ("up", RUNNER),
    ]
    assert {r.get("pair") for r in lines if r["kind"] == "up"} == {"p2-tbench"}
    assert sorted(r["instance_id"] for r in lines if r["kind"] == "down") == [MODEL, RUNNER]
    assert not pair.state_file("p2-model").exists()
    assert not pair.state_file("p2-runner").exists()
    assert out.strip().splitlines()[-1].startswith("pair p2-tbench: $")


@pytest.mark.integration
def test_refuses_above_the_combined_cap_or_without_yes(pair: Fake) -> None:
    capped = pair.invoke(*RUN_ALL[:-1], "5", "--yes")
    assert capped.exit_code == 1
    assert "could cost up to $5.25, above --max-cost $5.00" in capped.output
    without_yes = pair.invoke(*RUN_ALL)
    assert without_yes.exit_code == 1
    assert "refusing to rent without --yes" in without_yes.output
    assert pair.calls_named("create") == []


@pytest.mark.integration
@pytest.mark.parametrize("side", [MODEL, RUNNER])
def test_one_side_fails_to_arm_and_both_are_destroyed(pair: Fake, side: int) -> None:
    pair.scenario(**SCENARIO, armed_by_id={str(side): "not"})
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "the watchdog gave up and logged NOT ARMED" in result.output
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert runs(pair) == []
    assert files(pair, MODEL) == {}  # no pair key went anywhere
    assert "id_ed25519" not in files(pair, RUNNER)
    failed = list((pair.home / "logs").glob(f"*-{side}-up-failed-*.log"))
    assert len(failed) == 1  # diagnostics from the side that failed
    assert [r["kind"] for r in pair.ledger_lines()].count("down") == 2


@pytest.mark.integration
def test_a_refused_runner_destroys_the_model_at_once(pair: Fake) -> None:
    pair.scenario(**SCENARIO, create_rejects=[2001])
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "vast.ai refused to create from offer 2001" in result.output
    assert destroyed(pair) == [MODEL]
    # The runner was never created, so nothing waited on it before the model was destroyed.
    assert {c[2] for c in pair.calls_named("show", "instance")} == {str(MODEL)}
    assert not pair.state_file("p2-model").exists()


@pytest.mark.integration
def test_a_failed_model_skips_the_runner_and_still_pulls_both(pair: Fake) -> None:
    pair.scenario(**SCENARIO, exit_by_id={str(MODEL): 3})
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 3
    assert "the model side exited 3, so the runner did not run" in result.output
    assert [int(i) for i, _ in runs(pair)] == [MODEL]
    assert (pair.project / "logs" / "model" / "pulled.txt").exists()
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]


@pytest.mark.integration
def test_a_key_that_cannot_be_authorised_destroys_both(pair: Fake) -> None:
    pair.scenario(**SCENARIO, authorize_fails=True)
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "authorising the pair key on the model box failed: ssh exited 1" in result.output
    assert runs(pair) == []
    assert set(files(pair, RUNNER)) == {"instance_id", "api_key"}  # the watchdog's, not the pair's
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert list((pair.home / "tmp").glob("pair-*")) == []


@pytest.mark.integration
def test_options_belong_to_their_kind_of_stage(pair: Fake) -> None:
    for args, message in [
        (
            ("run-all", "--stage", "tbench", "--cheapest", "--model-max-dph", "1"),
            "needs --cheapest",
        ),
        ((*RUN_ALL, "--max-dph", "1"), "not --offer/--max-dph"),
        (("run-all", "--stage", "model", "--max-cost", "5"), "are for paired stages"),
        (("up", "--stage", "tbench", "--cheapest", "--max-dph", "1", "--yes"), "use run-all"),
    ]:
        result = pair.invoke(*args)
        assert result.exit_code != 0
        assert message in result.output, result.output
    assert pair.calls_named("create") == []


@pytest.mark.integration
def test_offers_and_down_cover_both_sides(pair: Fake) -> None:
    offers = pair.invoke("offers", "--stage", "tbench")
    assert offers.exit_code == 0, offers.output
    assert "== model side: stage model" in offers.output
    assert "== runner side: stage runner" in offers.output
    assert pair.invoke("down", "--stage", "tbench").exit_code == 1  # nothing to destroy

    pair.invoke("up", "--stage", "model", "--cheapest", "--max-dph", "2.5", "--yes")
    pair.invoke("up", "--stage", "runner", "--cheapest", "--max-dph", "1.0", "--yes")
    assert pair.state_file("p2-model").exists()
    assert pair.state_file("p2-runner").exists()
    down = pair.invoke("down", "--stage", "tbench")
    assert down.exit_code == 0, down.output
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]


@pytest.mark.e2e
def test_a_signal_mid_run_destroys_both(pair: Fake) -> None:
    extra = {"FAKE_SSH_HANG": "1", "FAKE_SSH_FILES": str(pair.root / "remote-files")}
    with _running(pair, *RUN_ALL, "--yes", **extra) as proc:
        assert proc.stdout is not None
        seen = []
        for line in proc.stdout:
            seen.append(line)
            if line.strip() == "remote: hanging":  # the model side's run
                break
        else:
            pytest.fail("the run never started:\n" + "".join(seen))
        proc.send_signal(signal.SIGTERM)
        rest, _ = proc.communicate(timeout=30)
    output = "".join(seen) + rest
    assert proc.returncode == 130, output
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert [r.kind for r in Store(pair.home).records()].count("down") == 2
    assert list((pair.home / "tmp").glob("pair-*")) == []
    assert json.loads((pair.home / "ledger.jsonl").read_text().splitlines()[0])["pair"] == (
        "p2-tbench"
    )


@pytest.mark.integration
def test_the_cost_cap_counts_expected_bandwidth(pair: Fake) -> None:
    pair.write_toml(
        PAIR_TOML.replace(
            'run = "bash gpu/serve.sh"', 'run = "bash gpu/serve.sh"\nexpected_download_gb = 100'
        )
    )
    # $3.75 + $1.50 of dph ceilings, plus 100 GB at the model offer's $0.004/GB.
    capped = pair.invoke(*RUN_ALL[:-1], "5.5", "--yes")
    assert capped.exit_code == 1
    assert "+ about $0.40 expected bandwidth = $5.65, --max-cost $5.50" in capped.output
    assert "could cost up to $5.65, above --max-cost $5.50" in capped.output
    assert pair.calls_named("create") == []


# The pair key and its preflight (0.12.1) ---------------------------------------------------------
# 2026-11-04, E's pair: the runner's tunnel was refused ("Permission denied (publickey)") by the
# model box after 12 minutes of setup. 0.12.0 appended the throwaway key to the model box's
# ~/.ssh/authorized_keys by hand; vast.ai's box let in only the keys vast.ai manages. The fake
# model box does the same: it lets in only keys attached through `vastai attach ssh`.


def preflights(fake: Fake) -> list[list[str]]:
    return [c for c in fake.ssh_calls() if "vastgpu-pair-auth-ok" in c[-1]]


def heavy(fake: Fake) -> list[str]:
    """Every push, and every run started, on either box."""
    return [c[-1] for c in fake.ssh_calls()
            if "tar -xf - -C" in c[-1] or remote_run.launched(c[-1])]  # fmt: skip


@pytest.mark.integration
def test_the_pair_key_goes_through_vast_ai_and_is_checked_before_anything_heavy(
    pair: Fake,
) -> None:
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    (attach,) = pair.calls_named("attach", "ssh")
    assert attach[2] == str(MODEL) and attach[3].startswith("ssh-ed25519 ")
    assert "vastgpu-pair p2-tbench" in attach[3]
    assert not any("PRIVATE KEY" in a for c in pair.vastai_calls() for a in c)
    assert "the runner (instance 7835611) logs in to the model box (instance 7835610) with the " \
        "pair key and may forward port 8000" in " ".join(result.output.split())  # fmt: skip
    calls = [c[-1] for c in pair.ssh_calls()]
    first_heavy = min(calls.index(h) for h in heavy(pair))
    (check,) = preflights(pair)
    assert calls.index(check[-1]) < first_heavy  # before any push, setup or run
    assert Path(next(a for a in check if a.startswith("UserKnownHostsFile="))).name == str(RUNNER)


@pytest.mark.integration
def test_a_key_the_model_box_does_not_take_fails_in_the_preflight_not_after_setup(
    pair: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression: 0.12.0 only appended the key by hand. The pair now stops at the
    preflight, before any push, setup or run, with the model box's ssh setup saved."""
    monkeypatch.setattr("vastgpu.core.vastai.attach_ssh", lambda instance_id, key: None)
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    out = " ".join(result.output.split())
    assert (
        "pair preflight: the runner (instance 7835611) cannot use the model box (instance "
        "7835610, ssh2281.vast.ai:10882) with the pair key: auth-failed: root@ssh2281.vast.ai: "
        "Permission denied (publickey). Nothing heavy ran on either box." in out
    )
    assert len(preflights(pair)) == PREFLIGHT_TRIES
    assert heavy(pair) == []
    (log,) = (pair.home / "logs").glob(f"p2-model-{MODEL}-pair-preflight-*.log")
    assert "AuthorizedKeysFile" in log.read_text() and "| == sshd settings" in result.output
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]
    assert [r["kind"] for r in pair.ledger_lines()].count("down") == 2


@pytest.mark.integration
def test_a_key_still_on_its_way_is_retried(pair: Fake) -> None:
    pair.scenario(**SCENARIO, pair_auth="after:2")  # vast.ai: "try again after a few seconds"
    sleeps = len(pair.clock.sleeps)
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 0, result.output
    assert len(preflights(pair)) == 3
    assert pair.clock.sleeps[sleeps:].count(10) >= 2


@pytest.mark.integration
def test_a_model_box_that_forbids_forwarding_fails_at_once(pair: Fake) -> None:
    pair.scenario(**SCENARIO, pair_forwarding="prohibited")
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "forwarding-refused: channel 0: open failed: administratively prohibited" in (
        " ".join(result.output.split())
    )
    assert len(preflights(pair)) == 1 and heavy(pair) == []


@pytest.mark.integration
def test_a_key_vast_ai_refuses_to_attach_destroys_both(pair: Fake) -> None:
    pair.scenario(**SCENARIO, attach_refuses=True)
    result = pair.invoke(*RUN_ALL, "--yes")
    assert result.exit_code == 1
    assert "vastai attach ssh: vast.ai refused the key" in result.output
    assert preflights(pair) == [] and heavy(pair) == []
    assert sorted(destroyed(pair)) == [MODEL, RUNNER]


SSH_STUB = """#!/bin/bash
# ssh as the runner would see it from a vast.ai model box: its banner, then the answer.
echo "Welcome to vast.ai. If authentication fails, try again after a few seconds." >&2
case " $* " in
  *" -W "*)
    if [ "$STUB_FWD" = prohibited ]; then
      echo "channel 0: open failed: administratively prohibited: open failed" >&2
    else
      echo "channel 0: open failed: connect failed: Connection refused" >&2
      echo "stdio forwarding failed" >&2
    fi
    exit 255 ;;
esac
if [ "$STUB_AUTH" = deny ]; then
  echo "root@ssh2281.vast.ai: Permission denied (publickey)." >&2
  exit 255
fi
echo "${@: -1}" | sed 's/^echo //'
"""


@pytest.mark.integration
@pytest.mark.parametrize(
    ("auth", "fwd", "answer"),
    [
        ("ok", "", "vastgpu-pair-ok"),
        ("deny", "",
         "auth-failed: Have fun! root@ssh2281.vast.ai: Permission denied (publickey). "),
        ("ok", "prohibited", "forwarding-refused: channel 0: open failed: administratively "
         "prohibited: open failed"),
    ],
)  # fmt: skip
def test_the_preflight_script_reads_what_ssh_says(
    tmp_path: Path, auth: str, fwd: str, answer: str
) -> None:
    """The runner's preflight shell, run by bash with an `ssh` that answers as a vast.ai model
    box did: with nothing on the model's port yet, "connect failed" is fine; a refused login
    and a box that forbids forwarding are not."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "ssh").write_text(SSH_STUB.replace(
        'echo "Welcome to vast.ai. If authentication fails, try again after a few seconds." >&2',
        'echo "Welcome to vast.ai. If authentication fails, try again after a few seconds." >&2\n'
        'echo "Have fun!" >&2'))  # fmt: skip
    (stub / "ssh").chmod(0o755)
    env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path), "STUB_AUTH": auth,
           "STUB_FWD": fwd}  # fmt: skip
    proc = subprocess.run(
        ["bash", "-c", preflight_command("ssh2281.vast.ai", 10882, 8000)],
        env=env, capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == answer.strip()
