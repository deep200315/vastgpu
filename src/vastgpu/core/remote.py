"""ssh to the instance and git on this Mac, always with argument lists."""

import shlex
import subprocess
import sys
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
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, errors="replace", timeout=timeout,
            check=False, start_new_session=True,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return 255, "", f"ssh timed out after {timeout:.0f}s"
    except FileNotFoundError:
        raise VastgpuError("ssh is not on PATH") from None
    return proc.returncode, proc.stdout, proc.stderr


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


def archive(repo: Path, out: Path, *, gzip: bool = True) -> None:
    git(repo, "archive", f"--format={'tar.gz' if gzip else 'tar'}", "-o", str(out), "HEAD")
