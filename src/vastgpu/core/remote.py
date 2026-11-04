"""ssh to the instance and git on this Mac, always with argument lists."""

import base64
import binascii
import hashlib
import re
import shlex
import subprocess
import tarfile
import tempfile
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


def fingerprints(known_hosts: Path) -> list[str]:
    """The SHA256 fingerprints of the keys in a known_hosts file, as ssh prints them (the hash
    of the key blob, base64 without padding). Lines that are not plain keys are skipped."""
    found = []
    text = known_hosts.read_text() if known_hosts.is_file() else ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            blob = base64.b64decode(parts[2], validate=True)
        except (binascii.Error, ValueError):
            continue
        digest = base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
        found.append(f"SHA256:{digest}")
    return found


_CHANGED = re.compile(r"REMOTE HOST IDENTIFICATION HAS CHANGED|Host key for \S+ has changed")
_SENT = re.compile(r"key sent by the remote host is\s+(SHA256:[A-Za-z0-9+/]+)")


def changed_host_key(stderr: str) -> str | None:
    """When ssh refused a host key that differs from the one recorded: the new key's
    fingerprint ("unknown" if ssh did not print it); else None."""
    if not _CHANGED.search(stderr):
        return None
    sent = _SENT.search(stderr)
    return sent.group(1) if sent else "unknown"


def _tail(text: str, limit: int = 600) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def ssh_push(argv: list[str], archive: Path, remote_dir: str, timeout: float = 1800) -> None:
    """Stream an uncompressed tar archive into `tar -x` on the instance over ssh.

    It needs only tar there: `vastai copy` runs rsync on both ends, and CUDA base images ship
    no rsync (the first real rental, 2026-11-03, failed at push that way). argv is ssh_argv with
    any command; the unpack command replaces it."""
    q = shlex.quote(remote_dir)
    command = [*argv[:-1], f"mkdir -p {q} && tar -xf - -C {q}"]
    try:
        with archive.open("rb") as data:
            proc = subprocess.run(
                command, stdin=data, capture_output=True, timeout=timeout, check=False,
                start_new_session=True,
            )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise VastgpuError(f"pushing into {remote_dir} timed out after {timeout:.0f}s") from None
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")
        raise VastgpuError(
            f"unpacking into {remote_dir} on the instance failed: ssh exited {proc.returncode}"
            + (f": {_tail(err)}" if err.strip() else " with no message")
        )


def ssh_pull(
    argv: list[str], remote_dir: str, path: str, dest: Path, tmp_dir: Path, timeout: float = 7200
) -> str | None:
    """Copy one results path back: `tar -c` on the instance, streamed over ssh into a temp
    file, then unpacked under dest with tarfile's "data" filter (no absolute paths, no
    escaping dest). Returns None on success, else what went wrong (exit code and stderr)."""
    command = [*argv[:-1], f"cd {shlex.quote(remote_dir)} && tar -cf - -- {shlex.quote(path)}"]
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".tar") as stream:
        try:
            proc = subprocess.run(
                command, stdout=stream, stderr=subprocess.PIPE, timeout=timeout, check=False,
                start_new_session=True,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return f"timed out after {timeout:.0f}s"
        except FileNotFoundError:
            raise VastgpuError("ssh is not on PATH") from None
        err = proc.stderr.decode(errors="replace")
        if proc.returncode != 0:
            return f"ssh exited {proc.returncode}" + (f": {_tail(err)}" if err.strip() else "")
        stream.flush()
        try:
            with tarfile.open(stream.name, mode="r:") as tar:
                tar.extractall(dest, filter="data")
        except (tarfile.TarError, OSError) as e:
            return f"the archive from the instance could not be unpacked: {e}"
    return None


def ssh_write(argv: list[str], data: bytes, remote_path: str, timeout: float = 120) -> None:
    """Write data to remote_path over ssh's stdin, readable by its owner only (umask 077), so
    a secret never appears on a command line. remote_path may start with $HOME/."""
    path = remote_path.removeprefix("$HOME/")
    target = f'"$HOME"/{shlex.quote(path)}' if path != remote_path else shlex.quote(path)
    parent = f'"$(dirname {target})"'
    command = [*argv[:-1], f"umask 077 && mkdir -p {parent} && cat > {target}"]
    try:
        proc = subprocess.run(
            command, input=data, capture_output=True, timeout=timeout, check=False,
            start_new_session=True,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise VastgpuError(f"writing {remote_path} timed out after {timeout:.0f}s") from None
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")
        raise VastgpuError(
            f"writing {remote_path} on the instance failed: ssh exited {proc.returncode}"
            + (f": {_tail(err)}" if err.strip() else "")
        )


def ssh_capture(argv: list[str], timeout: float = 120) -> tuple[int, str, str]:
    """Run ssh; return its exit code, stdout and stderr (255 and a note on a timeout)."""
    code, out, err = ssh_capture_bytes(argv, timeout)
    return code, out.decode(errors="replace"), err


def ssh_capture_bytes(argv: list[str], timeout: float = 120) -> tuple[int, bytes, str]:
    """ssh_capture with stdout as bytes, for log bytes counted exactly."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, timeout=timeout, check=False, start_new_session=True
        )
    except subprocess.TimeoutExpired:
        return 255, b"", f"ssh timed out after {timeout:.0f}s"
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None
    return proc.returncode, proc.stdout, proc.stderr.decode(errors="replace")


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


def archive(repo: Path, out: Path, *, gzip: bool = True) -> None:
    git(repo, "archive", f"--format={'tar.gz' if gzip else 'tar'}", "-o", str(out), "HEAD")
