"""Stages with vm = true: the search adds vms_enabled=true, offers show it, up waits longer,
and push and pull stream tar over ssh, as for every stage (`vastai copy` cannot copy paths of a
VM anyway)."""

import tomllib

import pytest

from tests.conftest import FIXTURES, INSTANCE_ID, PROJECT_TOML, WATCHDOG_KEY, Fake
from vastgpu.core import vastai
from vastgpu.core.project import offer_problems, stage_query
from vastgpu.schemas.project import ProjectConfig

KVM = "docker.io/vastai/kvm:ubuntu_terminal"
VM_TOML = (
    PROJECT_TOML.replace('gpu_names = ["H100_SXM"]', 'gpu_names = ["RTX_6000Ada"]')
    .replace("min_gpu_ram_gb = 80", "min_gpu_ram_gb = 40")
    .replace('image = "nvidia/cuda:13.2.1-devel-ubuntu24.04"', f'image = "{KVM}"\nvm = true')
)
STAGE = ("--stage", "kernels")
UP = ("up", *STAGE, "--offer", "2001", "--max-dph", "2.5")


def vm_stage(**changes: object) -> dict[str, object]:
    data = tomllib.loads(VM_TOML)
    data["stage"][0].update(changes)
    return data


@pytest.fixture
def vm(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(VM_TOML)
    fake.scenario(search="synthetic_offers_vm.json", vm_needs_credentials=True)
    fake.watchdog_key()
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    return fake


@pytest.mark.unit
def test_vm_stage_needs_a_kvm_image_and_a_kvm_image_needs_vm() -> None:
    stage = ProjectConfig.model_validate(vm_stage()).vast_stage("kernels")
    assert stage.vm
    assert stage_query(stage, "RTX_6000Ada").split()[-4:-3] == ["vms_enabled=true"]
    with pytest.raises(ValueError, match="needs a docker.io/vastai/kvm"):
        ProjectConfig.model_validate(vm_stage(image="nvidia/cuda:13.2.1-devel-ubuntu24.04"))
    with pytest.raises(ValueError, match="is a VM image; set vm = true"):
        ProjectConfig.model_validate(vm_stage(vm=False))
    with pytest.raises(ValueError, match="must not set 'vms_enabled'"):
        ProjectConfig.model_validate(vm_stage(extra_query=["vms_enabled=false"]))
    container = ProjectConfig.model_validate(tomllib.loads(PROJECT_TOML)).vast_stage("kernels")
    assert not container.vm
    assert "vms_enabled" not in stage_query(container, "H100_SXM")


@pytest.mark.unit
@pytest.mark.contract
def test_offers_carry_vms_enabled_and_a_vm_stage_refuses_machines_without_it() -> None:
    out = vastai.Output(stdout=(FIXTURES / "synthetic_offers_vm.json").read_text(), stderr="")
    yes, no = vastai.parse_offers(out)
    assert (yes.vms_enabled, no.vms_enabled) == (True, False)
    stage = ProjectConfig.model_validate(vm_stage()).vast_stage("kernels")
    assert offer_problems(stage, yes, 1.5) == []
    assert offer_problems(stage, no, 1.5) == [
        "the machine does not run VMs (vms_enabled is not true)"
    ]
    dph_total = vastai.Output(stdout=(FIXTURES / "synthetic_offers_dph_total.json").read_text(),
                              stderr="")  # fmt: skip
    assert vastai.parse_offers(dph_total)[0].vms_enabled is None  # older answers lack it


@pytest.mark.integration
def test_offers_command_searches_vms_and_shows_the_column(vm: Fake) -> None:
    result = vm.invoke("offers", *STAGE)
    assert result.exit_code == 0, result.output
    (search,) = vm.calls_named("search", "offers")
    assert "vms_enabled=true" in search[2].split()
    lines = result.output.splitlines()
    assert lines[0].split()[-8:] == ["VM", "$/GB", "dn", "$/GB", "up", "est.", "$", "location"]
    assert "yes" in lines[2].split() and "no" in lines[1].split()  # cheapest first
    assert "vm stage" in result.output


@pytest.mark.integration
def test_up_on_a_vm_records_it_and_waits_the_vm_timeouts(
    vm: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SSH_ARMED", "1")  # the watchdog never arms
    result = vm.invoke(*UP, "--yes")
    assert result.exit_code == 1
    # Fake clock: running at 10 s, then probes until past 10 + VASTGPU_VM_ARM_TIMEOUT_S (90).
    assert "watchdog not armed after 90s" in result.output
    assert len([c for c in vm.ssh_calls() if "vastgpu-watchdog armed" in c[-1]]) == 11
    up, down = vm.ledger_lines()
    assert (up["vm"], up["image"], up["gpu_name"]) == (True, KVM, "RTX 6000Ada")
    assert down["kind"] == "down"


@pytest.mark.integration
def test_up_refuses_an_offer_that_cannot_run_vms(vm: Fake) -> None:
    result = vm.invoke("up", *STAGE, "--offer", "2002", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 1
    assert "does not run VMs" in result.output
    assert vm.calls_named("create") == []


@pytest.mark.integration
def test_run_all_on_a_vm_moves_files_over_ssh(vm: Fake) -> None:
    vm.scenario(search="synthetic_offers_vm.json", remote_files=["results"])
    result = vm.invoke("run-all", *STAGE, "--offer", "2001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert vm.calls_named("copy") == []
    remote = [c[-1] for c in vm.ssh_calls()]
    assert "mkdir -p /workspace/p2 && tar -xf - -C /workspace/p2" in remote
    assert "cd /workspace/p2 && tar -cf - -- results" in remote
    assert (vm.project / "results" / "pulled.txt").exists()
    assert "warning: results path 'profiles' did not come back" in result.output
    up, down, cost = vm.ledger_lines()
    assert (up["kind"], up["vm"], down["kind"], cost["kind"]) == ("up", True, "down", "cost")


@pytest.mark.unit
def test_vm_false_keeps_vm_machines_out_and_unset_allows_both() -> None:
    """`vm = false` is explicit: searches add vms_enabled=false (the real search honoured it,
    2026-11-03: 43 of 43 offers false) and offers set up for VMs are refused."""
    out = vastai.Output(stdout=(FIXTURES / "synthetic_offers_vm.json").read_text(), stderr="")
    vm_machine, plain = vastai.parse_offers(out)
    data = tomllib.loads(
        PROJECT_TOML.replace('gpu_names = ["H100_SXM"]', 'gpu_names = ["RTX_6000Ada"]').replace(
            "min_gpu_ram_gb = 80", "min_gpu_ram_gb = 40"
        )
    )
    unset = ProjectConfig.model_validate(data).vast_stage("kernels")
    data["stage"][0]["vm"] = False
    container = ProjectConfig.model_validate(data).vast_stage("kernels")
    assert unset.vm is None
    assert "vms_enabled" not in stage_query(unset, "RTX_6000Ada")
    assert offer_problems(unset, vm_machine, 1.5) == offer_problems(unset, plain, 1.5) == []
    assert container.vm is False
    assert "vms_enabled=false" in stage_query(container, "RTX_6000Ada").split()
    assert offer_problems(container, plain, 1.5) == []
    assert offer_problems(container, vm_machine, 1.5) == [
        "the machine is set up for VMs and the stage says vm = false"
    ]


@pytest.mark.integration
def test_a_vm_stage_needs_the_watchdog_key_before_renting(vm: Fake) -> None:
    (vm.home / "watchdog_api_key").unlink()
    result = vm.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "vastai create api-key --name vastgpu-watchdog" in result.output
    assert vm.calls_named("create") == [] and vm.calls_named("search") == []
    vm.watchdog_key(mode=0o640)
    result = vm.invoke(*UP, "--yes")
    assert "readable by others (mode 640)" in result.output
    assert vm.calls_named("create") == []
    vm.watchdog_key(text="")  # 0 bytes, as a refused `vastai create api-key` leaves it
    result = vm.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "must hold the key alone, on one line" in result.output
    assert vm.calls_named("create") == [] and vm.watcher.starts == []


@pytest.mark.integration
def test_up_on_a_vm_hands_its_watchdog_the_id_and_key_over_ssh(vm: Fake) -> None:
    result = vm.invoke(*UP, "--yes")
    assert result.exit_code == 0, result.output
    assert "VM: handed the watchdog its instance id and the destroy-only key" in result.output
    got = vm.root / "remote-files" / str(INSTANCE_ID)
    assert (got / "instance_id").read_text() == str(INSTANCE_ID)
    assert (got / "api_key").read_text() == WATCHDOG_KEY  # the fake arms only after both
    commands = [c[-1] for c in vm.ssh_calls()]
    first_probe = next(i for i, c in enumerate(commands) if "vastgpu-watchdog armed" in c)
    assert [c for c in commands[:first_probe] if "cat > " in c] == [
        'umask 077 && mkdir -p "$(dirname /root/.vastgpu-watchdog/instance_id)" && '
        "cat > /root/.vastgpu-watchdog/instance_id",
        'umask 077 && mkdir -p "$(dirname /root/.vastgpu-watchdog/api_key)" && '
        "cat > /root/.vastgpu-watchdog/api_key",
    ]
    onstart = (vm.state / "onstart.sh").read_text()
    assert "VM: waiting for vastgpu to write the instance id and key" in onstart


@pytest.mark.integration
def test_the_watchdog_key_reaches_the_vm_and_nothing_else(vm: Fake) -> None:
    vm.scenario(
        search="synthetic_offers_vm.json", vm_needs_credentials=True, remote_files=["results"]
    )
    result = vm.invoke("run-all", *STAGE, "--offer", "2001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert WATCHDOG_KEY not in result.output
    key_file = vm.home / "watchdog_api_key"
    places = [vm.home, vm.state, vm.project, vm.vastai_log, vm.ssh_log]
    for place in places:
        files = [place] if place.is_file() else [p for p in place.rglob("*") if p.is_file()]
        for path in files:
            if path != key_file:
                assert WATCHDOG_KEY.encode() not in path.read_bytes(), path
    remote = [p for p in (vm.root / "remote-files").rglob("*") if p.is_file()]
    (delivered,) = [p for p in remote if p.read_bytes() == WATCHDOG_KEY.encode()]
    assert delivered.name == "api_key"


@pytest.mark.integration
def test_a_container_stage_needs_no_key_and_hands_nothing_over(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert not (fake.root / "remote-files").exists()
    assert "CONTAINER_ID or CONTAINER_API_KEY is not set" in (fake.state / "onstart.sh").read_text()
