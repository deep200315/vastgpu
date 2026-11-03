"""The onstart watchdog, run locally by bash with every tool it calls faked on a closed PATH:
curl (the destroy request), apt-get (installing curl when the image lacks it) and sleep. No
test reaches vast.ai: the PATH holds only these fakes and `date`."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from vastgpu.core import watchdog
from vastgpu.core.vastai import VastgpuError

KEY = "synthetic-key-123"  # pragma: allowlist secret (a test value)
URL = "https://console.vast.ai/api/v0/instances/7835610/"


def body(max_hours: float = 1.5) -> str:
    script = watchdog.render("p2-kernels", max_hours)
    return script.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]


def fake_curl(path: Path, code: str = "200") -> None:
    """Records argv; answers the -w format with `code`; a DELETE ends the loop, as a real
    destroy ends the container."""
    path.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$*" >> {path.parent / "curl.log"}\n'
        f'case "$*" in *DELETE*) echo "HTTP {code}"; kill $PPID;; *) printf "{code}";; esac\n'
    )
    path.chmod(0o755)


def tools(tmp_path: Path, *, curl: bool = True, apt: str | None = None) -> Path:
    """A closed PATH: date and the fakes, nothing else."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    date = shutil.which("date")
    assert date is not None
    (bin_dir / "date").symlink_to(date)
    (bin_dir / "sleep").write_text(f'#!/bin/bash\necho "$1" >> {tmp_path / "slept.log"}\n')
    (bin_dir / "sleep").chmod(0o755)
    if curl:
        fake_curl(bin_dir / "curl")
    if apt == "installs":
        (bin_dir / "apt-get").write_text(
            "#!/bin/bash\n"
            f'echo "$*" >> {tmp_path / "apt.log"}\n'
            'if [ "$1" = install ]; then /bin/cp "$0.curl" "${0%/*}/curl"; fi\n'
        )
        fake_curl(bin_dir / "apt-get.curl")
    elif apt == "fails":
        (bin_dir / "apt-get").write_text(
            f'#!/bin/bash\necho "$*" >> {tmp_path / "apt.log"}\nexit 100\n'
        )
    if apt:
        (bin_dir / "apt-get").chmod(0o755)
    return bin_dir


def run(tmp_path: Path, bin_dir: Path, **env: str) -> subprocess.CompletedProcess[str]:
    full = {
        "PATH": str(bin_dir),
        "HOME": str(tmp_path),
        "CONTAINER_ID": "7835610",
        "CONTAINER_API_KEY": KEY,
        **env,
    }
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(
        [bash, "-c", body()], env=full, capture_output=True, text=True, timeout=30, check=False
    )


@pytest.mark.unit
def test_watchdog_contents() -> None:
    script = watchdog.render("p2-kernels", 1.5)
    assert len(script) <= watchdog.ONSTART_LIMIT
    assert "sleep 10800" not in script and "sleep 5400\n" in script
    assert 'URL="https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"' in script
    assert '-H "Authorization: Bearer $CONTAINER_API_KEY"' in script
    assert "-X DELETE" in script and "-d '{}'" in script
    assert "pip" not in script and "python3" not in script  # nothing slow before arming
    assert "echo $CONTAINER_API_KEY" not in script and "${CONTAINER_API_KEY}" not in script
    assert ">> /var/log/vastgpu-watchdog.log" in script


@pytest.mark.integration
def test_with_curl_it_arms_at_once_and_destroys_after_the_deadline(tmp_path: Path) -> None:
    bin_dir = tools(tmp_path)
    proc = run(tmp_path, bin_dir)
    assert "vastgpu-watchdog armed instance=7835610" in proc.stdout
    assert "sleep_seconds=5400" in proc.stdout
    assert "API check: HTTP 200" in proc.stdout
    assert not (tmp_path / "apt.log").exists()  # curl was there: nothing installed
    assert (tmp_path / "slept.log").read_text() == "5400\n"
    check, destroy = (bin_dir / "curl.log").read_text().splitlines()
    assert check.endswith(f"-H Authorization: Bearer {KEY} {URL}")
    assert "-X DELETE" in destroy
    assert destroy.endswith(f"-d {{}} {URL}")
    assert KEY not in proc.stdout + proc.stderr  # the key is never printed


@pytest.mark.integration
def test_without_curl_it_installs_only_curl_then_arms(tmp_path: Path) -> None:
    bin_dir = tools(tmp_path, curl=False, apt="installs")
    proc = run(tmp_path, bin_dir)
    apt = (tmp_path / "apt.log").read_text().splitlines()
    assert apt == ["update -q", "install -y -q --no-install-recommends curl ca-certificates"]
    assert "no curl: apt-get install curl ca-certificates" in proc.stdout
    assert "apt-get exit 0" in proc.stdout
    assert "vastgpu-watchdog armed instance=7835610" in proc.stdout


@pytest.mark.integration
def test_when_curl_cannot_be_installed_it_says_not_armed(tmp_path: Path) -> None:
    bin_dir = tools(tmp_path, curl=False, apt="fails")
    proc = run(tmp_path, bin_dir)
    assert proc.returncode == 1
    assert "vastgpu-watchdog NOT ARMED: no curl" in proc.stdout
    assert " armed " not in proc.stdout


@pytest.mark.integration
def test_when_the_api_is_unreachable_it_says_not_armed(tmp_path: Path) -> None:
    bin_dir = tools(tmp_path, curl=False)
    fake_curl(bin_dir / "curl", code="000")
    proc = run(tmp_path, bin_dir)
    assert proc.returncode == 1
    assert "NOT ARMED: curl cannot reach https://console.vast.ai/api/v0" in proc.stdout


@pytest.mark.integration
@pytest.mark.parametrize("missing", ["CONTAINER_ID", "CONTAINER_API_KEY"])
def test_without_container_vars_it_refuses_to_arm(tmp_path: Path, missing: str) -> None:
    bin_dir = tools(tmp_path)
    env = {"CONTAINER_ID": "1", "CONTAINER_API_KEY": "k"}
    del env[missing]
    proc = subprocess.run(
        [shutil.which("bash") or "bash", "-c", body()],
        env={"PATH": str(bin_dir), **env},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 1
    assert "NOT ARMED" in proc.stdout and " armed " not in proc.stdout
    assert not (bin_dir / "curl.log").exists()


@pytest.mark.unit
def test_probe_answers_one_word_for_each_state(tmp_path: Path) -> None:
    log = tmp_path / "watchdog.log"
    probe = watchdog.armed_probe(1.5).replace(watchdog.LOG_PATH, str(log))
    bash = shutil.which("bash") or "bash"

    def answer() -> str:
        return subprocess.run(
            [bash, "-c", probe], capture_output=True, text=True, check=True,
            env={"PATH": os.environ["PATH"]},
        ).stdout.strip()  # fmt: skip

    assert answer() == "waiting"  # no log yet
    log.write_text("2026-11-03T14:52:00Z vastgpu-watchdog starting: label=p2-kernels\n")
    assert answer() == "waiting"
    log.write_text("2026-11-03T14:53:00Z vastgpu-watchdog NOT ARMED: no curl\n")
    assert answer() == "not-armed"
    log.write_text(
        "2026-11-03T14:53:00Z vastgpu-watchdog armed instance=1 deadline_utc=x sleep_seconds=5400\n"
    )
    assert answer() == "armed"


def vm_body(cred_dir: Path) -> str:
    script = watchdog.render("e-runner", 1.5, vm=True, cred_dir=str(cred_dir))
    return script.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]


def run_vm(tmp_path: Path, bin_dir: Path, cred_dir: Path) -> subprocess.CompletedProcess[str]:
    """As in a VM: no CONTAINER_ID or CONTAINER_API_KEY in the environment."""
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(
        [bash, "-c", vm_body(cred_dir)],
        env={"PATH": str(bin_dir), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.unit
def test_vm_watchdog_contents() -> None:
    script = watchdog.render("e-runner", 4, vm=True)
    assert len(script) <= watchdog.ONSTART_LIMIT
    assert "C=/root/.vastgpu-watchdog" in script
    assert "CONTAINER_ID or CONTAINER_API_KEY is not set" not in script
    assert 'CONTAINER_API_KEY="$(< "$C/api_key")"' in script  # a bash builtin, no cat
    assert "echo $CONTAINER_API_KEY" not in script


@pytest.mark.integration
def test_a_vm_watchdog_arms_with_the_id_and_key_vastgpu_wrote(tmp_path: Path) -> None:
    cred = tmp_path / "cred"
    cred.mkdir()
    (cred / "instance_id").write_text("7835610")
    (cred / "api_key").write_text(KEY)
    bin_dir = tools(tmp_path)
    proc = run_vm(tmp_path, bin_dir, cred)
    assert "VM: waiting for vastgpu to write the instance id and key" in proc.stdout
    assert "vastgpu-watchdog armed instance=7835610" in proc.stdout
    check, destroy = (bin_dir / "curl.log").read_text().splitlines()
    assert check.endswith(f"-H Authorization: Bearer {KEY} {URL}")
    assert destroy.endswith(f"-d {{}} {URL}")
    assert KEY not in proc.stdout + proc.stderr


@pytest.mark.integration
def test_a_vm_watchdog_without_its_id_and_key_says_not_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watchdog, "CRED_WAIT_S", 15)  # three 5 s polls
    bin_dir = tools(tmp_path)
    proc = run_vm(tmp_path, bin_dir, tmp_path / "nothing-here")
    assert proc.returncode == 1
    assert "NOT ARMED: no instance id and key from vastgpu after 15 s" in proc.stdout
    assert (tmp_path / "slept.log").read_text() == "5\n5\n5\n"
    assert not (bin_dir / "curl.log").exists()


@pytest.mark.unit
def test_the_watchdog_key_file_is_checked_but_never_echoed(tmp_path: Path) -> None:
    path = tmp_path / "watchdog_api_key"
    with pytest.raises(VastgpuError) as missing:
        watchdog.read_key(path)
    for text in (
        "vastai create api-key --name vastgpu-watchdog --permission_file",
        watchdog.WATCHDOG_KEY_PERMISSIONS,
        f"> {path})",
        f"chmod 600 {path}",
    ):
        assert text in str(missing.value)
    path.write_text(KEY + "\n")
    path.chmod(0o644)
    with pytest.raises(VastgpuError, match=r"readable by others \(mode 644\): chmod 600"):
        watchdog.read_key(path)
    path.chmod(0o600)
    assert watchdog.read_key(path) == KEY.encode()
    for bad in ("", "\n", f"{KEY}\n{KEY}\n", f"api-key created {KEY}"):
        path.write_text(bad)
        with pytest.raises(VastgpuError, match="must hold the key alone") as err:
            watchdog.read_key(path)
        assert KEY not in str(err.value)


@pytest.mark.unit
def test_the_permissions_allow_only_destroy() -> None:
    perms = json.loads(watchdog.WATCHDOG_KEY_PERMISSIONS)
    assert perms == {
        "api": {"instance_write": {"api.instance.destroy": {"constraints": {"id": {"gte": 1}}}}}
    }
