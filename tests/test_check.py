"""check: finds the tools and the key, and never prints the key."""

import json
from pathlib import Path

import pytest

from tests.conftest import Fake

pytestmark = pytest.mark.integration

FAKE_KEY = "synthetic-test-key-0123456789abcdef"


def test_env_key_is_never_printed(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAST_API_KEY", FAKE_KEY)
    result = fake.invoke("check")
    assert result.exit_code == 0, result.output
    assert "API key configured (VAST_API_KEY is set)" in result.output
    assert "vastai 1.10.0" in result.output
    assert FAKE_KEY not in result.output


def test_key_file_is_only_checked_for_existence(fake: Fake) -> None:
    key_file = Path(fake.env["HOME"]) / ".config" / "vastai" / "vast_api_key"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(FAKE_KEY)
    key_file.chmod(0o000)  # unreadable: check must not need its contents
    try:
        result = fake.invoke("check")
    finally:
        key_file.chmod(0o600)
    assert result.exit_code == 0, result.output
    assert f"API key configured ({key_file} exists)" in result.output
    assert FAKE_KEY not in result.output


def test_online_key_check_prints_only_the_result(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VAST_API_KEY", FAKE_KEY)
    result = fake.invoke("check", "--online")
    assert "key accepted" in result.output
    assert fake.calls_named("show", "instances") == [["show", "instances", "--raw"]]

    # An error whose message echoes the key and account details: only the class is shown.
    noisy = fake.root / "noisy_error.json"
    msg = f"bad key {FAKE_KEY} for owner@example.com"
    noisy.write_text(json.dumps({"error": True, "status_code": 401, "msg": msg}))
    fake.scenario(stderr={"show instances": str(noisy)})
    result = fake.invoke("check", "--online")
    assert result.exit_code == 1
    assert "key check failed: HTTP 401" in result.output
    assert FAKE_KEY not in result.output and "owner@example.com" not in result.output


def test_missing_key_fails(fake: Fake) -> None:
    result = fake.invoke("check")
    assert result.exit_code == 1
    assert "no API key" in result.output


def test_missing_tools_fail(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = fake.root / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("VAST_API_KEY", FAKE_KEY)
    result = fake.invoke("check")
    assert result.exit_code == 1
    assert "FAIL  vastai is not on PATH" in result.output
    assert "FAIL  ssh not on PATH" in result.output


@pytest.mark.integration
def test_check_reports_the_watchdog_key_for_vm_stages(fake: Fake) -> None:
    from tests.conftest import WATCHDOG_KEY
    from tests.test_vm import VM_TOML

    assert "watchdog key" not in fake.invoke("check").output  # no VM stage here
    fake.write_toml(VM_TOML)
    missing = fake.invoke("check")
    assert "FAIL  watchdog key for VM stages kernels: a VM stage's watchdog needs" in (
        missing.output
    )
    assert "stage kernels: watchdog inside the instance (onstart)" in missing.output
    fake.watchdog_key(text="")  # a 0-byte file, as a failed `vastai create api-key` leaves
    assert "FAIL  watchdog key for VM stages kernels:" in fake.invoke("check").output
    fake.watchdog_key()
    present = fake.invoke("check")
    assert "ok    watchdog key for VM stages kernels:" in present.output
    assert WATCHDOG_KEY not in present.output


@pytest.mark.integration
def test_check_prints_each_stages_watchdog_and_a_mac_one_needs_no_key(fake: Fake) -> None:
    from tests.test_mac_watchdog import MAC_TOML

    fake.write_toml(MAC_TOML)
    result = fake.invoke("check")
    assert result.exit_code == 1  # only for the API key this fake home lacks
    assert (
        "stage kernels: watchdog on this Mac (the instance is protected only while this Mac "
        "is on and online)" in result.output
    )
    assert "watchdog key" not in result.output
    assert [ln for ln in result.output.splitlines() if ln.startswith("FAIL")] == [
        "FAIL  no API key: run `vastai set api-key <key>` in your own terminal"
    ]
