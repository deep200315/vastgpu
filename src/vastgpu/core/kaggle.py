"""Calls to the official `kaggle` CLI, and strict parsing of what it prints.

Facts from the kaggle 2.2.5 source (`kaggle/cli.py`, `kaggle/api/kaggle_api_extended.py`) and
kaggle-cli's docs (docs/kernels.md, docs/kernels_metadata.md, docs/datasets.md):
- The CLI exits 1 after an HTTP error, an API exception or a ValueError (cli.py main()). But
  `datasets create` and `datasets version` report a refused upload by printing
  "Dataset creation error: ..." / "Dataset version creation error: ..." and exit 0, so their
  success line is required here, not just the exit code.
- `datasets create` makes a private dataset unless `-u/--public` is passed ("default is
  private"); vastgpu never passes it, and refuses any answer that says "public".
- `datasets status <id> --format json` prints {"status": ..., "current_version_number": N};
  status is DatabundleVersionStatus's name in lower case (kagglesdk dataset_enums.py), "ready"
  once the files can be mounted.
- `kernels push -p <dir> -t <seconds>` prints "Kernel version N successfully pushed.  Please
  check progress at <url>" or "Kernel push error: ...".
- `kernels status <id>` prints `<id> has status "<status>"`, where <status> is a
  KernelWorkerStatus (QUEUED, RUNNING, COMPLETE, ERROR, CANCEL_REQUESTED, CANCEL_ACKNOWLEDGED,
  NEW_SCRIPT; kagglesdk kernels_enums.py) formatted as `KernelWorkerStatus.COMPLETE`, then
  `Failure message: "..."` when there is one. It has no machine-readable format.
- `kernels output <id> -p <dir> -o` downloads the session's output files (all pages) under
  their own relative names, and its log as `<kernel-slug>.log`.
- `kaggle quota --format csv` reports the account's weekly GPU quota (used, remaining, total).

vastgpu never reads ~/.kaggle: the CLI uses the owner's own login.
"""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from vastgpu.core.vastai import VastgpuError

CONFIRMED_VERSION = "2.2.5"  # the kaggle release whose source these parsers were checked against
TIMEOUT_S = 1800.0  # uploads of a project archive can take a while

# Terminal kernel statuses; everything else in KernelWorkerStatus is still going.
DONE = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
KNOWN_STATUSES = DONE | {"QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEW_SCRIPT"}
DATASET_FAILED = {"failed", "deleted"}

_VERSION = re.compile(r"^Kaggle CLI (\S+)$", re.M)
_STATUS = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"')
_FAILURE = re.compile(r'^Failure message: "(.*)"$', re.M)
_PUSHED = re.compile(r"^Kernel version (\d+) successfully pushed\.", re.M)


class KaggleError(VastgpuError):
    """The kaggle CLI failed or printed something vastgpu does not recognise."""


@dataclass(frozen=True)
class DatasetStatus:
    status: str  # e.g. "ready"
    version: int | None


@dataclass(frozen=True)
class KernelStatus:
    status: str  # a KernelWorkerStatus name, e.g. "COMPLETE"
    failure: str | None

    @property
    def done(self) -> bool:
        return self.status in DONE


def _tail(text: str, limit: int = 400) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def call(args: list[str], timeout: float = TIMEOUT_S) -> str:
    """Run `kaggle <args>`; return stdout, raise KaggleError on a non-zero exit."""
    try:
        proc = subprocess.run(
            ["kaggle", *args], capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError:
        raise KaggleError("kaggle is not on PATH: `uv tool install kaggle --with six`") from None
    except subprocess.TimeoutExpired:
        raise KaggleError(f"kaggle {' '.join(args[:2])} timed out after {timeout:.0f}s") from None
    if proc.returncode != 0:
        raise KaggleError(
            f"kaggle {' '.join(args[:2])} failed ({proc.returncode}): "
            f"{_tail(proc.stderr or proc.stdout)}"
        )
    return proc.stdout


def version() -> str:
    out = call(["--version"], timeout=60)
    match = _VERSION.search(out)
    if match is None:
        raise KaggleError(f"kaggle --version printed {_tail(out)!r}")
    return match.group(1)


def dataset_status(dataset: str) -> DatasetStatus | None:
    """None when the dataset cannot be read (it does not exist yet, or it is not ours)."""
    try:
        out = call(["datasets", "status", dataset, "--format", "json"], timeout=120)
    except KaggleError:
        return None
    try:
        data = json.loads(out)
        status = data["status"]
        number = data.get("current_version_number")
    except (json.JSONDecodeError, KeyError, TypeError):
        raise KaggleError(f"datasets status printed {_tail(out)!r}") from None
    if not isinstance(status, str) or not (number is None or isinstance(number, int)):
        raise KaggleError(f"datasets status printed {_tail(out)!r}")
    return DatasetStatus(status=status, version=number)


def _upload(args: list[str], success: str, what: str) -> None:
    out = call(args)
    if "public" in out.lower():
        raise KaggleError(
            f"{what}: kaggle says the dataset is PUBLIC; make it private on kaggle.com now "
            f"({_tail(out)})"
        )
    if success not in out:
        raise KaggleError(f"{what} failed: {_tail(out)}")


def dataset_create(folder: Path) -> None:
    """A new private dataset from folder (dataset-metadata.json plus files). Never --public;
    -t keeps tabular files as they are (by default Kaggle converts them to CSV)."""
    _upload(
        ["datasets", "create", "-p", str(folder), "-t", "-q"],
        "Your private Dataset is being created",
        "datasets create",
    )


def dataset_version(folder: Path, message: str) -> None:
    _upload(
        ["datasets", "version", "-p", str(folder), "-m", message, "-t", "-q"],
        "Dataset version is being created",
        "datasets version",
    )


def kernels_push(folder: Path, timeout_s: int) -> int:
    """Push and start the kernel in folder; return the new kernel version number."""
    out = call(["kernels", "push", "-p", str(folder), "-t", str(timeout_s)])
    match = _PUSHED.search(out)
    if match is None:
        raise KaggleError(f"kernels push failed: {_tail(out)}")
    return int(match.group(1))


def kernels_status(kernel: str) -> KernelStatus:
    out = call(["kernels", "status", kernel], timeout=120)
    match = _STATUS.search(out)
    if match is None:
        raise KaggleError(f"kernels status printed {_tail(out)!r}")
    status = match.group(1).upper()
    if status not in KNOWN_STATUSES:
        raise KaggleError(f"kernels status: unknown status {status!r}")
    failure = _FAILURE.search(out)
    return KernelStatus(status=status, failure=failure.group(1) if failure else None)


def kernels_output(kernel: str, folder: Path) -> None:
    call(["kernels", "output", kernel, "-p", str(folder), "-o", "-q"])
