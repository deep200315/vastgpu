"""ssh to the instance and git on this Mac, always with argument lists."""

import subprocess
import sys
from pathlib import Path

from vastgpu.core.vastai import VastgpuError


def _ssh_options(known_hosts: Path) -> list[str]:
    # vast.ai reuses host:port pairs across instances, so each instance gets its own
    # known_hosts file; accept-new then trusts the first key and rejects a changed one.
    return [
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=30",
    ]  # fmt: skip


def ssh_argv(host: str, port: int, known_hosts: Path, command: str) -> list[str]:
    return ["ssh", "-p", str(port), *_ssh_options(known_hosts), f"root@{host}", command]


def scp_argv(port: int, known_hosts: Path, source: str, dest: str) -> list[str]:
    """scp with the same host-key and batch options as ssh; -r copies directories."""
    return ["scp", "-r", "-P", str(port), *_ssh_options(known_hosts), source, dest]


def scp(argv: list[str], timeout: float = 3600) -> tuple[int, str]:
    """Run scp; return its exit code and stderr."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False,
            start_new_session=True,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return 255, f"scp timed out after {timeout:.0f}s"
    except FileNotFoundError:
        raise VastgpuError("scp is not on PATH") from None
    return proc.returncode, proc.stderr


def ssh_quiet(argv: list[str], timeout: float = 120) -> int:
    """Run ssh and return its exit code; output is captured and dropped."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, timeout=timeout, check=False, start_new_session=True
        )
        return proc.returncode
    except subprocess.TimeoutExpired:
        return 255
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None


def ssh_stream(argv: list[str], log_path: Path) -> int:
    """Run ssh, print its output live and tee it to log_path. Returns the remote exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None
    with proc, log_path.open("w") as log:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            return proc.wait()
        except BaseException:
            proc.kill()
            raise


def git(repo: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        raise VastgpuError("git is not on PATH") from None
    if proc.returncode != 0:
        raise VastgpuError(f"git {' '.join(args)} in {repo} failed: {proc.stderr.strip()}")
    return proc.stdout


def require_clean(repo: Path) -> str:
    """The HEAD sha of a repo whose tree is clean (no changes, no untracked files)."""
    if not (repo / ".git").exists():
        raise VastgpuError(f"{repo} is not a git repository")
    dirty = git(repo, "status", "--porcelain").strip()
    if dirty:
        raise VastgpuError(
            f"{repo} has uncommitted changes; commit them first (push ships HEAD only):\n{dirty}"
        )
    return git(repo, "rev-parse", "HEAD").strip()


def archive(repo: Path, out: Path) -> None:
    git(repo, "archive", "--format=tar.gz", "-o", str(out), "HEAD")
