"""Calls to the official `vastai` CLI, always with --raw, and strict parsing of what it prints.

Facts from the vastai 1.10.0 source (PyPI sdist, sha256 c31aa285...084f) that shape this file:
- `--raw` is a global flag accepted after any subcommand (cli/parser.py apwrap.add_argument).
- On an HTTP error, --raw prints {"error": true, "status_code": N, "msg": ...} to *stderr*
  and the process still exits 0 (cli/main.py:54-64 and 250-251). So the exit code alone
  proves nothing; stderr is checked for that object on every call.
- Anything that is not the expected JSON shape raises VastaiError. It is never treated as
  an empty result.
"""

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError

from vastgpu.schemas.vast import CreateResult, DestroyResult, Instance, InvoiceLine, Offer

CONFIRMED_VERSION = "1.10.0"  # the vastai release whose source these parsers were checked against
API_TIMEOUT_S = 300.0


class VastgpuError(Exception):
    """A failure vastgpu reports to the owner and exits non-zero on."""


class VastaiError(VastgpuError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NotFound(VastaiError):
    """vast.ai answered 404 (docs: destroy-instance returns 404 "Instance not found")."""


@dataclass(frozen=True)
class Output:
    stdout: str
    stderr: str


def _tail(text: str, limit: int = 400) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def _error_object(stderr: str) -> dict[str, Any] | None:
    for line in stderr.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("error"):
            return obj
    return None


def call(args: list[str], timeout: float | None = API_TIMEOUT_S) -> Output:
    """Run `vastai <args> --raw` with an argument list (never a shell)."""
    argv = ["vastai", *args, "--raw"]
    what = "vastai " + " ".join(args[:2])
    try:
        # A new session keeps a terminal Ctrl-C away from the child: vastgpu decides what a
        # signal means (run-all turns it into a clean unwind that still destroys).
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            start_new_session=True,
        )
    except FileNotFoundError:
        raise VastaiError(
            "vastai is not on PATH; install it in your own terminal: uv tool install vastai"
        ) from None
    except subprocess.TimeoutExpired:
        raise VastaiError(f"{what} timed out after {timeout:.0f}s") from None
    err = _error_object(proc.stderr)
    if err is not None:
        status = err.get("status_code")
        code = status if isinstance(status, int) else None
        msg = f"{what} failed: HTTP {status}: {err.get('msg')}"
        raise NotFound(msg, code) if code == 404 else VastaiError(msg, code)
    if proc.returncode != 0:
        raise VastaiError(
            f"{what} exited {proc.returncode}: {_tail(proc.stderr or proc.stdout)}",
            proc.returncode,
        )
    return Output(proc.stdout, proc.stderr)


def _json(out: Output, what: str) -> Any:
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        raise VastaiError(
            f"{what}: expected JSON, got: {_tail(out.stdout) or '(nothing)'}"
        ) from None


def _model[M: BaseModel](model: type[M], data: Any, what: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, x['loc'])) or '(root)'}: {x['msg']}" for x in e.errors()
        )
        raise VastaiError(f"{what}: unexpected shape ({problems})") from None


def version() -> str:
    """`vastai --version` is handled by argparse before any network call (cli/main.py:155)."""
    try:
        proc = subprocess.run(
            ["vastai", "--version"], capture_output=True, text=True, timeout=60, check=False
        )
    except FileNotFoundError:
        raise VastaiError("vastai is not on PATH") from None
    except subprocess.TimeoutExpired:
        raise VastaiError("vastai --version timed out") from None
    text = proc.stdout.strip()
    if proc.returncode != 0 or not re.fullmatch(r"\d+\.\d+\.\d+\S*", text):
        raise VastaiError(f"vastai --version failed: {_tail(proc.stderr or proc.stdout)}")
    return text


def parse_offers(out: Output) -> list[Offer]:
    data = _json(out, "search offers")
    if not isinstance(data, list):
        raise VastaiError(f"search offers: expected a JSON list, got {type(data).__name__}")
    return [_model(Offer, row, "search offers") for row in data]


def search_offers(query: str, limit: int, storage_gb: int) -> list[Offer]:
    # `vastai search offers '<query>' -o 'dph' --limit N` (docs.vast.ai/cli/reference/search-offers;
    # offers.py:22-33). `-o dph` is aliased to dph_total (api/query.py:173). `--storage` is the
    # disk size dph_total is priced with (offers.py:31, default 5 GiB), so pass the stage's disk.
    out = call(
        [
            "search",
            "offers",
            query,
            "-o",
            "dph",
            "--limit",
            str(limit),
            "--storage",
            str(storage_gb),
        ]
    )
    return parse_offers(out)


def show_charges(since: date) -> list[InvoiceLine]:
    """Charge lines from the start of the UTC day `since` until now. A date, not a time: the
    CLI filters rows by their timestamp, which is the start of the day (billing.py:72-95)."""
    out = call(
        ["show", "invoices", "--only_charges", "--start_date", since.isoformat()], timeout=120
    )
    data = _json(out, "show invoices")
    if not isinstance(data, list):
        raise VastaiError(f"show invoices: expected a JSON list, got {type(data).__name__}")
    return [_model(InvoiceLine, row, "show invoices") for row in data]


def create_instance(offer_id: int, image: str, disk_gb: int, label: str, onstart_file: str) -> int:
    # Flags confirmed in instances.py:122-150 and docs.vast.ai/cli/reference/create-instance.
    # --onstart is read locally as a file (instances.py:84-86). The id is `new_contract`.
    out = call(
        [
            "create", "instance", str(offer_id),
            "--image", image,
            "--disk", str(disk_gb),
            "--ssh", "--direct",
            "--label", label,
            "--cancel-unavail",
            "--onstart", onstart_file,
        ]
    )  # fmt: skip
    return _model(CreateResult, _json(out, "create instance"), "create instance").new_contract


def parse_instance(out: Output) -> Instance | None:
    """None when vast.ai says the instance does not exist: instances.py:51-53 prints
    {"instances": null} in --raw mode."""
    data = _json(out, "show instance")
    if isinstance(data, dict) and set(data) == {"instances"} and data["instances"] is None:
        return None
    return _model(Instance, data, "show instance")


def show_instance(instance_id: int) -> Instance | None:
    # `vastai show instance <id>` (docs.vast.ai/cli/reference/show-instance; instances.py:41-58).
    try:
        return parse_instance(call(["show", "instance", str(instance_id)]))
    except NotFound:
        return None


def destroy_instance(instance_id: int) -> None:
    # `vastai destroy instance <id> -y`. In 1.10.0 it asks "[y/N]" on stdin unless -y is given,
    # and on EOF it prints "Aborted." and destroys nothing (instances.py:226-248). The docs page
    # (docs.vast.ai/cli/reference/destroy-instance) does not list -y yet; the source does.
    # It also discards the API result, so --raw prints nothing on success (instances.py:248).
    out = call(["destroy", "instance", str(instance_id), "-y"])
    if out.stdout.strip():
        _model(DestroyResult, _json(out, "destroy instance"), "destroy instance")


def attach_ssh(instance_id: int, public_key: str) -> None:
    """`vastai attach ssh <id> <public key>`: vast.ai's own way to let a key into one instance
    (POST /instances/<id>/ssh/, api/keys.py:69-81). A key appended to the instance's
    ~/.ssh/authorized_keys by hand was refused there (2026-11-04, a vllm/vllm-openai container),
    while the keys vast.ai manages worked. Only a public key ever goes on this command line: the
    CLI itself refuses a private one (cli/util.py:314-333). It prints the API's answer as a
    Python dict, --raw or not (cli/commands/keys.py:200-207), so only a refusal is checked."""
    if "PRIVATE KEY" in public_key or not public_key.startswith("ssh-"):
        raise VastgpuError("attach_ssh takes one public key line")
    out = call(["attach", "ssh", str(instance_id), public_key.strip()])
    if re.search(r"""['"]success['"]:\s*False""", out.stdout):
        raise VastaiError(f"vastai attach ssh: vast.ai refused the key: {_tail(out.stdout)}")


def list_instances() -> int:
    """Read-only `vastai show instances --raw`: a flat JSON list (instances.py:1060-1063)."""
    data = _json(call(["show", "instances"]), "show instances")
    if not isinstance(data, list):
        raise VastaiError(f"show instances: expected a JSON list, got {type(data).__name__}")
    return len(data)


SSH_URL = re.compile(r"ssh://root@([A-Za-z0-9.-]+):(\d+)")


def ssh_url(instance_id: int) -> tuple[str, int]:
    # `vastai ssh-url <id>` prints plain text `ssh://root@<host>:<port>` even with --raw,
    # or `error: ...` (misc.py:153-225; docs.vast.ai/cli/reference/ssh-url).
    out = call(["ssh-url", str(instance_id)])
    match = SSH_URL.fullmatch(out.stdout.strip())
    if not match:
        raise VastaiError(f"ssh-url: expected ssh://root@host:port, got: {_tail(out.stdout)}")
    return match.group(1), int(match.group(2))
