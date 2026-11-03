"""The test policy itself, and the guarantees that make a rental's records safe provenance.

Network access fails in tests and in the processes they start; the fakes, not the real vastai
and ssh, answer every call; every fixture is labelled; the secret scan works; and no API key ever
reaches the ledger, the state files, the logs, the CLI's arguments or the output.
"""

import os
import pwd
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import FAKES, FIXTURES, NETGUARD_DIR, Fake
from tests.netguard.sitecustomize import NetworkBlockedError
from vastgpu.core.store import Store

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_connect_and_dns_are_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("192.0.2.1", 443), timeout=1)  # TEST-NET-1, never routable
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("console.vast.ai", 443)


@pytest.mark.unit
def test_child_python_processes_are_blocked_too() -> None:
    env = {**os.environ, "PYTHONPATH": str(NETGUARD_DIR)}
    code = "import socket; socket.create_connection(('192.0.2.1', 443), timeout=1)"
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode != 0
    assert "network access is blocked in tests" in proc.stderr


@pytest.mark.unit
def test_the_fakes_shadow_the_real_tools(fake: Fake) -> None:
    """Were the real vastai first on PATH, a test could rent a GPU with the owner's key."""
    path = fake.env["PATH"]
    assert shutil.which("vastai", path=path) == str(FAKES / "vastai")
    assert shutil.which("ssh", path=path) == str(FAKES / "ssh")
    assert shutil.which("scp", path=path) == str(FAKES / "scp")
    assert shutil.which("kaggle", path=path) == str(FAKES / "kaggle")
    real_home = pwd.getpwuid(os.getuid()).pw_dir
    assert Path(fake.env["HOME"]).resolve() != Path(real_home).resolve()  # no ~/.config/vastai


@pytest.mark.unit
def test_every_fixture_file_is_in_the_fixture_register() -> None:
    register = (FIXTURES / "README.md").read_text()
    for path in sorted(FIXTURES.iterdir()):
        if path.name != "README.md":
            assert f"`{path.name}`" in register, f"{path.name} is not in tests/fixtures/README.md"


@pytest.mark.integration
def test_no_key_reaches_any_record(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    env_key = "canary-env-" + "7f3a9c2e4b1d6f80"  # pragma: allowlist secret (a fake key)
    file_key = "canary-file-" + "0d5e8b2a9c4f7e13"  # pragma: allowlist secret (a fake key)
    monkeypatch.setenv("VAST_API_KEY", env_key)
    key_file = Path(fake.env["HOME"]) / ".config" / "vastai" / "vast_api_key"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(file_key)

    result = fake.invoke("run-all", "--stage", "kernels", "--offer", "1001", "--max-dph", "2.5",
                         "--yes")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert len(Store(fake.home).records()) == 2  # an up and a down, both valid

    written = [p for p in fake.home.rglob("*") if p.is_file()]
    assert any(p.name == "ledger.jsonl" for p in written)
    assert any(p.parent.name == "logs" for p in written)
    places = {str(p): p.read_text(errors="replace") for p in written}
    places["output"] = result.output
    places["vastai argv"] = fake.vastai_log.read_text()
    places["ssh argv"] = fake.ssh_log.read_text()
    for where, text in places.items():
        assert env_key not in text and file_key not in text, f"an API key reached {where}"


@pytest.mark.integration
def test_secret_scan_catches_a_planted_key(tmp_path: Path) -> None:
    """`make secrets` runs this hook over every tracked file; it must fail on a real-looking key."""
    planted = tmp_path / "settings.py"
    planted.write_text(f'AWS_ACCESS_KEY_ID = "{"AKIA" + "Q7ZT4HMWNC2XJ5LR"}"\n')
    hook = Path(sys.executable).with_name("detect-secrets-hook")
    proc = subprocess.run(
        [str(hook), "--baseline", str(ROOT / ".secrets.baseline"), str(planted)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(NETGUARD_DIR)},
    )
    assert proc.returncode == 1
    assert "AWS Access Key" in proc.stdout
