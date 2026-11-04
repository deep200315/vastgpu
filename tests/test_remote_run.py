"""The detached run's own scripts, run for real by bash on this machine (the "ssh" here is
`bash -c`), with HOME in a temp folder: what the instance runs, and how `wait` reads it."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.conftest import FakeClock
from vastgpu.core import remote_run
from vastgpu.core.remote_run import BoxGone, Poll, Unreachable, launch, parse, wait


def local(command: str) -> list[str]:
    return ["bash", "-c", command]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    yield tmp_path


def run_dir(home: Path, run_id: str) -> Path:
    return home / ".vastgpu-run" / run_id


class GoClock(FakeClock):
    """Makes `go` exist at the given sleep, so a run that waits for it finishes then."""

    def __init__(self, go: Path | None = None, at: int = 0) -> None:
        super().__init__()
        self.go, self.at = go, at

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        if self.go is not None and len(self.sleeps) == self.at:
            self.go.touch()


def waiting(run_id: str, log: Path, clock: FakeClock, **kw: object) -> int | None:
    warnings: list[str] = []
    args: dict[str, object] = {
        "clock": clock,
        "poll_s": 30.0,
        "box_gone": lambda: False,
        "warn": warnings.append,
    } | kw
    return wait(local, run_id, log, **args)  # type: ignore[arg-type]


@pytest.mark.unit
def test_status_lines_parse_or_count_as_unreachable() -> None:
    assert parse(b"exit 3\n--- vastgpu log\nhello\n") == Poll("exit", 3, b"hello\n")
    assert parse(b"running\n--- vastgpu log\n") == Poll("running", None, b"")
    for bad in (b"", b"running\n", b"exit x\n--- vastgpu log\n", b"what\n--- vastgpu log\n"):
        with pytest.raises(Unreachable):
            parse(bad)
    command = "export A='b c' && cd /w && ( true ) && ( run )"
    assert remote_run.launched(remote_run.launch_command("r1", command)) == ("r1", command)
    assert remote_run.launched("bash -c 'echo hi'") is None
    assert remote_run.launched("unbalanced 'quote") is None


@pytest.mark.integration
def test_a_finished_run_gives_its_exit_code_and_log(home: Path, tmp_path: Path) -> None:
    log = tmp_path / "logs" / "r1.log"
    launch(local, "r1", "echo hello; echo oops >&2; exit 3")
    assert waiting("r1", log, FakeClock()) == 3
    assert log.read_text() == "hello\noops\n"
    d = run_dir(home, "r1")
    assert (d / "exit").read_text() == "3\n" and (d / "cmd.sh").is_file()


@pytest.mark.integration
def test_a_run_still_going_is_polled_until_it_ends(home: Path, tmp_path: Path) -> None:
    go = tmp_path / "go"
    command = f"echo first; while [ ! -e {go} ]; do sleep 0.05; done; echo second"
    launch(local, "r2", command)
    clock = GoClock(go, at=2)
    log = tmp_path / "r2.log"
    assert waiting("r2", log, clock) == 0
    assert clock.sleeps[:2] == [30.0, 30.0]  # polled while it ran
    assert log.read_text() == "first\nsecond\n"  # each byte once, across polls


@pytest.mark.integration
def test_a_run_whose_process_died_without_an_exit_code_crashed(home: Path, tmp_path: Path) -> None:
    launch(local, "r3", "echo before; kill -9 $PPID; exit 0")  # its run.sh dies first
    assert waiting("r3", tmp_path / "r3.log", FakeClock()) is None
    assert not (run_dir(home, "r3") / "exit").exists()


@pytest.mark.integration
def test_a_run_the_instance_never_got_is_started_or_counts_as_crashed(
    home: Path, tmp_path: Path
) -> None:
    started: list[str] = []

    def start() -> None:
        started.append("r4")
        launch(local, "r4", "exit 5")

    assert waiting("r4", tmp_path / "r4.log", FakeClock(), start=start) == 5
    assert started == ["r4"]
    assert waiting("r5", tmp_path / "r5.log", FakeClock()) is None  # nothing to start it with


@pytest.mark.integration
def test_launching_twice_starts_one_run(home: Path, tmp_path: Path) -> None:
    count = tmp_path / "count"
    launch(local, "r6", f"echo x >> {count}")
    launch(local, "r6", f"echo x >> {count}")  # resume after a crash mid-launch, say
    assert waiting("r6", tmp_path / "r6.log", FakeClock()) == 0
    assert count.read_text() == "x\n"


@pytest.mark.integration
def test_a_long_log_comes_back_whole_in_pieces(home: Path, tmp_path: Path) -> None:
    size = remote_run.LIMIT * 2 + 1000
    launch(local, "r7", f"head -c {size} /dev/zero | tr '\\0' 'a'")
    log = tmp_path / "r7.log"
    clock = FakeClock()
    assert waiting("r7", log, clock) == 0
    assert log.stat().st_size == size


@pytest.mark.unit
def test_an_unreachable_instance_is_retried_until_vast_ai_says_it_is_gone(tmp_path: Path) -> None:
    asked: list[int] = []
    warnings: list[str] = []

    def gone() -> bool:
        asked.append(1)
        return len(asked) == 3

    clock = FakeClock()
    with pytest.raises(BoxGone, match="the instance is gone"):
        wait(
            lambda command: ["false"],  # ssh exits 1 every time
            "r8",
            tmp_path / "r8.log",
            clock=clock,
            poll_s=30.0,
            box_gone=gone,
            warn=warnings.append,
        )
    assert clock.sleeps == [30.0, 30.0]
    assert len(warnings) == 1 and "cannot reach the instance (ssh exited 1" in warnings[0]
