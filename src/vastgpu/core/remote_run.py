"""The stage's run, detached on the instance, so it outlives the Mac that started it.

The owner's Mac loses power about hourly (power cuts, 2026-11-04), and each cut killed
`run-all` with the ssh session that carried the run. So `run` no longer streams over one ssh
session. It starts the command on the instance in its own session (`setsid`, SIGHUP ignored),
with stdin from /dev/null and output to a file, then polls over short ssh calls until the run
has written its exit code. A run started this way keeps going whatever happens to the Mac, and
`vastgpu resume` re-attaches to it by its id.

On the instance, under $HOME/.vastgpu-run/<run id>/:
- cmd.sh   the command, as `run` used to send it (exports, cd, setup, run)
- run.sh   records its pid, runs cmd.sh, then writes cmd.sh's exit code to `exit`
- started  a directory: `mkdir` is atomic, so launching twice starts one run
- pid, log, exit

Each poll prints the run's status (running, `exit <code>`, crashed: its process is gone
without an exit code, starting, or absent: never launched) and the log bytes since the last
poll, at most 1 MiB, which the Mac appends to its own copy of the log and echoes. Both
scripts need bash and coreutils (`tail`, `head`), and `setsid` where there is one.
"""

import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vastgpu.core import remote
from vastgpu.core.clock import Clock
from vastgpu.core.vastai import VastgpuError

ROOT = ".vastgpu-run"  # under the instance's $HOME
LIMIT = 1 << 20  # log bytes per poll
MARK = b"--- vastgpu log\n"
START_GRACE_S = 60.0  # a launched run that has written no pid by then has crashed
LAUNCH_NAME, STATUS_NAME = "vastgpu-launch", "vastgpu-status"

# $1 run id, $2 the command. Bash builtins wherever they do.
_LAUNCH = r"""D="$HOME/.vastgpu-run/$1"
mkdir -p "$D" || exit 1
if mkdir "$D/started" 2>/dev/null; then
  printf '%s\n' "$2" > "$D/cmd.sh"
  printf '%s\n' 'trap "" HUP' 'echo $$ > "${0%/*}/pid"' 'bash "${0%/*}/cmd.sh"' \
    'echo $? > "${0%/*}/exit"' > "$D/run.sh"
  if command -v setsid >/dev/null 2>&1; then
    setsid bash "$D/run.sh" > "$D/log" 2>&1 < /dev/null &
  else
    bash "$D/run.sh" > "$D/log" 2>&1 < /dev/null &
  fi
fi
i=0
while [ $i -lt 100 ] && [ ! -s "$D/pid" ] && [ ! -s "$D/exit" ]; do
  sleep 0.1 2>/dev/null || break
  i=$((i + 1))
done
echo "vastgpu: run $1 launched"
"""

# $1 run id, $2 log offset, $3 most bytes. The exit file is read again after a dead pid, as
# the run may have finished between the two checks.
_STATUS = r"""D="$HOME/.vastgpu-run/$1"
alive() {
  local args
  if [ -r "/proc/$2/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$2/cmdline")
  elif command -v ps >/dev/null 2>&1; then args=$(ps -p "$2" -o args= 2>/dev/null)
  else kill -0 "$2" 2>/dev/null; return; fi
  [[ $args == *"$1/run.sh"* ]]
}
if [ -s "$D/exit" ]; then s="exit $(< "$D/exit")"
elif [ ! -d "$D/started" ]; then s=absent
elif [ ! -s "$D/pid" ]; then s=starting
elif alive "$1" "$(< "$D/pid")"; then s=running
elif [ -s "$D/exit" ]; then s="exit $(< "$D/exit")"
else s=crashed; fi
echo "$s"
echo "--- vastgpu log"
if [ -f "$D/log" ]; then tail -c "+$(($2 + 1))" "$D/log" | head -c "$3"; fi
exit 0
"""


def launch_command(run_id: str, command: str) -> str:
    return shlex.join(["bash", "-c", _LAUNCH, LAUNCH_NAME, run_id, command])


def status_command(run_id: str, offset: int, limit: int = LIMIT) -> str:
    return shlex.join(["bash", "-c", _STATUS, STATUS_NAME, run_id, str(offset), str(limit)])


def launched(command: str) -> tuple[str, str] | None:
    """(run id, the stage's command) of a launch_command; None for any other command."""
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if len(argv) == 6 and argv[:2] == ["bash", "-c"] and argv[3] == LAUNCH_NAME:
        return argv[4], argv[5]
    return None


class Unreachable(VastgpuError):
    """ssh did not answer (or answered nonsense): the network, or the instance, is down."""


class BoxGone(VastgpuError):
    """vast.ai says the instance no longer exists: its watchdog or vast.ai destroyed it."""


@dataclass(frozen=True)
class Poll:
    status: str  # running | starting | crashed | absent | exit
    code: int | None  # the exit code when status is exit
    chunk: bytes  # log bytes since the offset


def parse(out: bytes) -> Poll:
    head, sep, chunk = out.partition(MARK)
    line = head.decode(errors="replace").strip()
    if not sep or not line:
        raise Unreachable(f"unexpected answer from the run's status: {line[:200]!r}")
    if line.startswith("exit "):
        try:
            return Poll("exit", int(line.split()[1]), chunk)
        except ValueError:
            raise Unreachable(f"unexpected exit line: {line[:200]!r}") from None
    if line not in ("running", "starting", "crashed", "absent"):
        raise Unreachable(f"unexpected status: {line[:200]!r}")
    return Poll(line, None, chunk)


Ssh = Callable[[str], list[str]]  # remote command -> ssh argv


def launch(ssh: Ssh, run_id: str, command: str) -> None:
    code, out, err = remote.ssh_capture(ssh(launch_command(run_id, command)), timeout=120)
    if code != 0 or f"run {run_id} launched" not in out:
        raise VastgpuError(
            f"starting run {run_id} on the instance failed: ssh exited {code}: "
            f"{(err or out).strip()[-300:] or 'no message'}"
        )


def poll(ssh: Ssh, run_id: str, offset: int) -> Poll:
    code, out, err = remote.ssh_capture_bytes(ssh(status_command(run_id, offset)), timeout=120)
    if code != 0:
        raise Unreachable(f"ssh exited {code}: {err.strip()[-200:] or 'no message'}")
    return parse(out)


def wait(
    ssh: Ssh,
    run_id: str,
    log_path: Path,
    *,
    clock: Clock,
    poll_s: float,
    box_gone: Callable[[], bool],
    warn: Callable[[str], None],
    start: Callable[[], None] | None = None,
) -> int | None:
    """Poll until the run has an exit code (returned) or crashed (None), echoing and keeping
    the log. A run the instance does not know is started with start(), or counts as crashed
    without one. ssh failures are retried every poll; BoxGone once vast.ai says the instance
    is gone."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.touch()
    offset = log_path.stat().st_size
    since_start: float | None = None
    failures = 0
    while True:
        try:
            p = poll(ssh, run_id, offset)
            failures = 0
        except Unreachable as e:
            failures += 1
            if box_gone():
                raise BoxGone(f"the instance is gone (run {run_id} cannot finish)") from None
            if failures in (1, 10) or failures % 60 == 0:
                warn(f"cannot reach the instance ({e}); still waiting for run {run_id}")
            clock.sleep(poll_s)
            continue
        if p.chunk:
            with log_path.open("ab") as f:
                f.write(p.chunk)
            sys.stdout.write(p.chunk.decode(errors="replace"))
            sys.stdout.flush()
            offset += len(p.chunk)
        if len(p.chunk) >= LIMIT:
            continue  # more log is waiting: read it before deciding anything
        if p.status == "exit":
            return p.code
        if p.status == "crashed":
            return None
        if p.status == "absent":
            if start is None:
                return None
            start()
            start = None
            continue
        if p.status == "starting":
            since_start = clock.monotonic() if since_start is None else since_start
            if clock.monotonic() - since_start > START_GRACE_S:
                return None
        clock.sleep(poll_s)
