"""The sweep agent: an opt-in launchd LaunchAgent that runs `vastgpu sweep --quiet` at login and
every 5 minutes, so a rental past its deadline is destroyed within 5 minutes of the owner
logging in after a restart (a Mac watchdog dies with the Mac).

It is persistent configuration on the owner's Mac, so nothing installs it but `vastgpu
sweep-agent install`. It writes ~/Library/LaunchAgents/local.vastgpu.sweep.plist (RunAtLoad,
StartInterval 300) and loads it with `launchctl bootstrap gui/<uid>`; `uninstall` unloads it
(`launchctl bootout`) and deletes the file. The job runs this vastgpu's Python, with a PATH
that finds the same `vastai`, and VASTGPU_HOME set; its output goes to
$VASTGPU_HOME/logs/sweep-agent.log. The plist carries no key: VAST_API_KEY is never copied
into it, so the agent's `vastai` reads the owner's key file (`vastai set api-key`) itself.
"""

import os
import plistlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vastgpu.core.store import Store
from vastgpu.core.vastai import VastgpuError

LABEL = "local.vastgpu.sweep"
INTERVAL_S = 300
LOG_NAME = "sweep-agent.log"
SYSTEM_PATH = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def program() -> list[str]:
    return [sys.executable, "-P", "-m", "vastgpu.cli", "sweep", "--quiet"]


def environment(store: Store) -> dict[str, str]:
    """launchd starts jobs with a bare PATH; this one finds the `vastai` found here. Paths
    only: never a key."""
    dirs = [str(Path(found).parent)] if (found := shutil.which("vastai")) else []
    dirs += [str(Path(sys.executable).parent), *SYSTEM_PATH]
    env = {"PATH": ":".join(dict.fromkeys(dirs)), "VASTGPU_HOME": str(store.home)}
    if xdg := os.environ.get("XDG_CONFIG_HOME"):  # where vastai looks for its key file
        env["XDG_CONFIG_HOME"] = xdg
    return env


def plist(store: Store) -> dict[str, Any]:
    log = str(store.logs_dir / LOG_NAME)
    return {
        "Label": LABEL,
        "ProgramArguments": program(),
        "EnvironmentVariables": environment(store),
        "WorkingDirectory": str(store.home),
        "RunAtLoad": True,
        "StartInterval": INTERVAL_S,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    if shutil.which("launchctl") is None:
        raise VastgpuError("no launchctl: the sweep agent is a macOS LaunchAgent")
    try:
        return subprocess.run(
            ["launchctl", *args], capture_output=True, text=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired:
        raise VastgpuError(f"launchctl {args[0]} timed out") from None


def _domain() -> str:
    return f"gui/{os.getuid()}"


def loaded() -> bool:
    return _launchctl("print", f"{_domain()}/{LABEL}").returncode == 0


def key_file_ready() -> bool:
    """vastai's key file exists and is non-empty (never read): the agent cannot see a key that
    lives only in VAST_API_KEY."""
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    key = base / "vastai" / "vast_api_key"
    return key.is_file() and key.stat().st_size > 0


def install(store: Store) -> Path:
    """Write the plist and load it (again, if it was loaded); its path."""
    store.ensure()
    path = plist_path()
    if loaded():
        _launchctl("bootout", f"{_domain()}/{LABEL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".plist.tmp")
    tmp.write_bytes(plistlib.dumps(plist(store)))
    tmp.chmod(0o644)
    os.replace(tmp, path)
    done = _launchctl("bootstrap", _domain(), str(path))
    if done.returncode != 0:
        raise VastgpuError(
            f"launchctl bootstrap {_domain()} {path} exited {done.returncode}: "
            f"{(done.stderr or done.stdout).strip()[-300:]}"
        )
    return path


def uninstall() -> bool:
    """Unload and delete it; False when there was nothing to remove."""
    path = plist_path()
    was = loaded()
    if was:
        _launchctl("bootout", f"{_domain()}/{LABEL}")
    if path.exists():
        path.unlink()
        return True
    return was


@dataclass(frozen=True)
class Status:
    path: Path
    installed: bool
    loaded: bool
    last_exit: int | None
    log: Path


def status(store: Store) -> Status:
    out = _launchctl("print", f"{_domain()}/{LABEL}")
    match = re.search(r"last exit code = (-?\d+)", out.stdout) if out.returncode == 0 else None
    return Status(
        path=plist_path(),
        installed=plist_path().exists(),
        loaded=out.returncode == 0,
        last_exit=int(match.group(1)) if match else None,
        log=store.logs_dir / LOG_NAME,
    )
