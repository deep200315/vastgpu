"""A VM's ssh host key: learnt while it boots, one change allowed there, pinned once the guest has
booted, strict ever after. On 2026-11-04 E's runner VM 59091621 answered ssh during boot with
one key and a minute later with another, and the pair key's write was refused ("Host key for
[76.71.171.67]:14370 has changed"). The fake ssh presents host keys as that VM did."""

import subprocess
from pathlib import Path

import pytest

from tests.conftest import FIXTURES, INSTANCE_ID, Fake
from tests.fakes_keys import HOST_KEYS
from tests.test_mac_watchdog import MAC_TOML
from tests.test_pair import PAIR_TOML, RUN_ALL, RUNNER, SCENARIO, destroyed
from tests.test_vm import UP
from vastgpu.core import remote, rental

STAGE = ("--stage", "kernels")


def fp(name: str, tmp: Path) -> str:
    """The fingerprint ssh-keygen prints for one of the fake's host keys."""
    known = tmp / f"fp-{name}"
    known.write_text(f"[h]:1 ssh-ed25519 {HOST_KEYS[name]}\n")
    out = subprocess.run(["ssh-keygen", "-l", "-f", str(known)], capture_output=True,
                         text=True, check=True).stdout  # fmt: skip
    return out.split()[1]


@pytest.mark.unit
def test_fingerprints_are_the_ones_ssh_keygen_prints(tmp_path: Path) -> None:
    known = tmp_path / "known"
    known.write_text(
        f"[h]:1 ssh-ed25519 {HOST_KEYS['A']}\n[h]:1 ssh-ed25519 not-base64!\n# comment\n"
    )
    assert remote.fingerprints(known) == [fp("A", tmp_path)]
    assert remote.fingerprints(tmp_path / "missing") == []


@pytest.mark.unit
@pytest.mark.contract
def test_a_changed_host_key_is_read_from_what_ssh_said_on_the_rental() -> None:
    said = (FIXTURES / "recorded_ssh_host_key_changed.txt").read_text()
    assert remote.changed_host_key(said) == "SHA256:Bz60xZbR/xUzQAZDEB7OtgLLxnrGY2rrMjD6B3j4fvM"
    assert remote.changed_host_key("root@h: Permission denied (publickey).") is None
    assert remote.changed_host_key("Host key for [h]:1 has changed") == "unknown"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("out", "done"),
    [
        ("systemd running", True),
        ("systemd degraded", True),  # a unit failed: the boot is over all the same
        ("systemd starting", False),
        ("cloud-init running\nsystemd running", False),
        ("cloud-init done\nsystemd running", True),
        ("cloud-init error\nsystemd degraded", True),
        ("systemd ", True),  # no systemctl answer: nothing to wait on
        ("remote: setup done", True),
    ],
)
def test_the_boot_marker(out: str, done: bool) -> None:
    assert rental.booted(out)[0] is done


@pytest.fixture
def mac(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake.write_toml(MAC_TOML)
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    return fake


def scenario(fake: Fake, keys: list[str], boot: list[str] | None = None) -> None:
    fake.scenario(
        search="synthetic_offers_vm.json",
        host_keys_by_id={str(INSTANCE_ID): keys},
        boot_by_id={str(INSTANCE_ID): boot or ["running"]},
    )


def pinned(fake: Fake, instance: int = INSTANCE_ID) -> str:
    return (fake.home / "known_hosts" / str(instance)).read_text()


@pytest.mark.integration
def test_a_host_key_that_changes_once_while_the_vm_boots_is_pinned_after_the_boot(
    mac: Fake, tmp_path: Path
) -> None:
    scenario(mac, ["A", "B"], ["starting", "running"])
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert (
        f"instance {INSTANCE_ID}: its host key changed while it booted ({fp('A', tmp_path)} -> "
        f"{fp('B', tmp_path)}), as a VM's may once" in out
    )
    assert f"VM booted (systemd running, cloud-init absent); host key pinned: {fp('B', tmp_path)}" \
        in out  # fmt: skip
    assert HOST_KEYS["B"] in pinned(mac) and HOST_KEYS["A"] not in pinned(mac)
    assert not (mac.home / "known_hosts" / f"{INSTANCE_ID}.boot").exists()
    assert mac.invoke("push", *STAGE).exit_code == 0  # every later connection: key B


@pytest.mark.integration
def test_a_host_key_that_changes_after_the_pin_still_fails(mac: Fake) -> None:
    scenario(mac, ["A", "A", "B"])  # booted at the first answer: A pinned; B on the third
    assert mac.invoke(*UP, "--yes").exit_code == 0
    result = mac.invoke("push", *STAGE)
    assert result.exit_code == 1
    assert "Host key verification failed." in result.output
    assert HOST_KEYS["A"] in pinned(mac) and HOST_KEYS["B"] not in pinned(mac)  # untouched


@pytest.mark.integration
def test_a_second_change_while_booting_is_refused(mac: Fake) -> None:
    scenario(mac, ["A", "B", "B", "C"], ["starting", "starting", "running"])
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 1
    assert "its host key changed a second time while it booted" in result.output
    assert mac.calls_named("destroy") != []
    assert not (mac.home / "known_hosts" / str(INSTANCE_ID)).exists()  # nothing was pinned


@pytest.mark.integration
def test_a_vm_that_never_says_it_booted_is_pinned_after_the_wait(mac: Fake) -> None:
    scenario(mac, ["A"], ["starting"])
    result = mac.invoke(*UP, "--yes")
    assert result.exit_code == 0, result.output
    assert "not booted after 90s (booting: systemd starting, cloud-init absent); pinning" in (
        " ".join(result.output.split())
    )
    assert HOST_KEYS["A"] in pinned(mac)


@pytest.mark.integration
def test_a_container_pins_its_key_at_first_contact_without_a_boot_wait(fake: Fake) -> None:
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert not any("systemctl is-system-running" in c[-1] for c in fake.ssh_calls())


E_PAIR = PAIR_TOML.replace("vm = true", 'vm = true\nwatchdog = "mac"')  # E's runner


@pytest.mark.integration
@pytest.mark.parametrize("settle", [True, False])
def test_e_s_pair_with_a_runner_whose_key_changes_while_it_boots(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, settle: bool
) -> None:
    """Pair attempt 3, replayed. With the boot wait (0.12.2) the pair goes through; without it
    (0.12.1) the pair key's write to the runner meets the new key and the pair fails."""
    fake.write_toml(E_PAIR)
    fake.scenario(
        **SCENARIO,
        host_keys_by_id={str(RUNNER): ["A", "B"]},
        boot_by_id={str(RUNNER): ["starting", "running"]},
    )
    monkeypatch.setenv("FAKE_SSH_FILES", str(fake.root / "remote-files"))
    if not settle:
        monkeypatch.setattr(rental, "settle_host_key", lambda ctx, state, budget: None)
    result = fake.invoke(*RUN_ALL, "--yes")
    if settle:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 1
        assert "Host key verification failed." in result.output
        assert "writing $HOME/.vastgpu-pair/id_ed25519 on the instance failed" in result.output
    assert sorted(destroyed(fake)) == [7835610, RUNNER]
