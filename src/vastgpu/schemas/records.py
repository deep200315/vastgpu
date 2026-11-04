"""vastgpu's own records: the per-label state file and the append-only ledger.

One ledger is shared by every project on this Mac, and each project may run its own vastgpu
version (vastgpu 0.7.0 crashed on a 0.8.0 record's new `pair` field). So every record is read
tolerantly: a field this version does not know is kept (and written back with a state file),
and a ledger line of a kind it does not know is kept as UnknownRecord and left out of sums.
Each ledger line records the vastgpu version that wrote it.
"""

from datetime import datetime
from importlib.metadata import version
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

WRITER = version("vastgpu")


class Tolerant(BaseModel):
    """Unknown fields are kept, not refused: other vastgpu versions share these files."""

    model_config = ConfigDict(extra="allow", frozen=True)


class Versioned(Tolerant):
    # The vastgpu version that wrote the line (Store.append stamps it); None before 0.10.0.
    vastgpu: str | None = None


class InstanceState(Tolerant):
    """`instances/<label>.json`: the instance this project+stage currently rents."""

    project: str
    stage: str
    label: str
    project_dir: str
    instance_id: int
    offer_id: int
    started_at: AwareDatetime
    max_dph: float
    max_hours: float
    # What was rented, for provenance. None only in state files written before vastgpu kept them.
    image: str | None = None  # the stage's image ref as passed to create (a digest ref pins it)
    gpu_name: str | None = None  # the offer's gpu_name, e.g. "H100 SXM"
    num_gpus: int | None = None
    vm: bool = False  # a KVM virtual machine (stage vm = true), not a container
    pair: str | None = None  # the paired stage's label when rented as one side of a pair
    # The stage's watchdog: "instance" (onstart) or "mac" (a process on this Mac, whose pid
    # `down` stops once the instance is gone). A str, so another version's value still reads.
    watchdog: str = "instance"
    watchdog_pid: int | None = None
    dph: float | None = None  # real dph_total, once read back from the instance
    # When the watchdog destroys the instance: read from its log once it armed, or for a Mac
    # watchdog, create + max_hours.
    deadline_utc: AwareDatetime | None = None
    git_commit: str | None = None  # set by push
    extra_commits: dict[str, str] = Field(default_factory=dict)  # repo dir name -> sha
    # How far the rental got, so `resume` carries on after the Mac died (0.12.0): created, up
    # (running and armed), pushed, running (run_id started on the instance, detached), ran
    # (run_exit: its exit code, None if it died without one) and pulled. None: written before
    # 0.12.0, so resume cannot tell.
    phase: str | None = None
    run_id: str | None = None
    run_exit: int | None = None
    pair_connected: bool = False  # a pair's runner holds the throwaway key to the model box
    # The boot and arm timeouts this rental waits with (VASTGPU_*_TIMEOUT_S when it was
    # created): the boot one counts from create, also on resume, and the sweep adds both to an
    # inside watchdog's deadline it never read.
    boot_timeout_s: float | None = None
    arm_timeout_s: float | None = None


class UpRecord(Versioned):
    kind: Literal["up"] = "up"
    label: str
    project: str
    stage: str
    project_dir: str
    instance_id: int
    offer_id: int
    dph: float
    started_at: AwareDatetime
    max_hours: float
    max_dph: float
    image: str | None = None  # None only in ledger lines written before vastgpu kept them
    gpu_name: str | None = None
    num_gpus: int | None = None
    vm: bool = False
    pair: str | None = None  # the paired stage's label when rented as one side of a pair
    watchdog: str = "instance"  # "mac" when a process on this Mac destroys it (0.11.0)

    @classmethod
    def open(cls, state: InstanceState, dph: float) -> "UpRecord":
        return cls(
            label=state.label,
            project=state.project,
            stage=state.stage,
            project_dir=state.project_dir,
            instance_id=state.instance_id,
            offer_id=state.offer_id,
            dph=dph,
            started_at=state.started_at,
            max_hours=state.max_hours,
            max_dph=state.max_dph,
            image=state.image,
            gpu_name=state.gpu_name,
            num_gpus=state.num_gpus,
            vm=state.vm,
            pair=state.pair,
            watchdog=state.watchdog,
        )


class DownRecord(Versioned):
    kind: Literal["down"] = "down"
    label: str
    instance_id: int
    dph: float
    started_at: AwareDatetime
    ended_at: AwareDatetime
    hours: float
    cost: float
    reason: str

    @classmethod
    def close(
        cls, state: InstanceState, dph: float, ended_at: datetime, reason: str
    ) -> "DownRecord":
        hours = max(0.0, (ended_at - state.started_at).total_seconds() / 3600)
        return cls(
            label=state.label,
            instance_id=state.instance_id,
            dph=dph,
            started_at=state.started_at,
            ended_at=ended_at,
            hours=hours,
            cost=dph * hours,
            reason=reason,
        )


class KaggleRunState(Tolerant):
    """`kaggle/<label>.json`: the Kaggle kernel run `push` started and `pull` has not closed."""

    project: str
    stage: str
    label: str
    project_dir: str
    kernel: str  # owner/kernel-slug
    kernel_version: int
    dataset: str  # owner/dataset-slug, private
    dataset_version: int | None
    machine_shape: str
    timeout_hours: float
    git_commit: str
    extra_commits: dict[str, str] = Field(default_factory=dict)
    pushed_at: AwareDatetime


class KaggleRecord(Versioned):
    """One Kaggle kernel run, written by `pull`. Free in dollars; it spends GPU quota."""

    kind: Literal["kaggle"] = "kaggle"
    label: str
    project: str
    stage: str
    project_dir: str
    kernel: str
    kernel_version: int
    dataset: str
    dataset_version: int | None
    machine_shape: str
    git_commit: str
    extra_commits: dict[str, str] = Field(default_factory=dict)
    started_at: AwareDatetime  # when push started the kernel
    ended_at: AwareDatetime  # when vastgpu first saw it finished
    # Wall-clock hours from push to finish as vastgpu saw them: an upper bound on the GPU
    # quota the session used (queueing counts here, perhaps not in Kaggle's count).
    hours: float
    status: str  # the final KernelWorkerStatus, e.g. COMPLETE
    exit_code: int | None  # the stage's own exit code, from vastgpu-exit.json
    missing_results: list[str] = Field(default_factory=list)


class BilledCost(Tolerant):
    """What vast.ai billed for one instance, from its invoice lines (`vastai show invoices`).
    dph covers GPU and storage while the instance exists; bandwidth is billed per GB on top."""

    gpu_usd: float = 0.0
    storage_usd: float = 0.0
    download_usd: float = 0.0
    upload_usd: float = 0.0
    other_usd: float = 0.0  # lines vastgpu could not classify; see `other`
    download_gb: float = 0.0
    upload_gb: float = 0.0
    lines: int  # invoice lines summed
    other: list[str] = Field(default_factory=list)  # their descriptions

    @property
    def bandwidth_usd(self) -> float:
        return self.download_usd + self.upload_usd

    @property
    def total_usd(self) -> float:
        return self.gpu_usd + self.storage_usd + self.bandwidth_usd + self.other_usd


class CostRecord(Versioned):
    """An instance's billed cost, read from vast.ai's invoices after down (or by
    `ledger --reconcile`). A later record for the same instance replaces an earlier one."""

    kind: Literal["cost"] = "cost"
    label: str
    instance_id: int
    fetched_at: AwareDatetime
    billed: BilledCost


class UnknownRecord(Tolerant):
    """A ledger line of a kind this version does not know (written by a newer vastgpu)."""

    kind: str


KNOWN_RECORDS: dict[str, type[Tolerant]] = {
    "up": UpRecord,
    "down": DownRecord,
    "kaggle": KaggleRecord,
    "cost": CostRecord,
}
LedgerRecord = UpRecord | DownRecord | KaggleRecord | CostRecord | UnknownRecord


def parse_record(data: dict[str, Any]) -> LedgerRecord:
    model = KNOWN_RECORDS.get(str(data.get("kind")), UnknownRecord)
    return model.model_validate(data)  # type: ignore[return-value]


class Rental(BaseModel):
    """One row of `vastgpu ledger`: an up record joined with its down record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    project_dir: str
    stage: str
    instance_id: int
    offer_id: int
    dph: float
    started_at: AwareDatetime
    ended_at: AwareDatetime | None
    hours: float  # so far, for an open rental
    cost: float  # so far, for an open rental, at the instance's dph (GPU and storage only)
    open: bool
    pair: str | None = None
    billed: BilledCost | None = None  # from vast.ai's invoices, once read


class LedgerSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rentals: list[Rental]
    closed_hours: float
    closed_cost: float
    open_count: int
    open_cost_so_far: float
    kaggle_runs: list[KaggleRecord] = Field(default_factory=list)
    kaggle_hours_last_7_days: float = 0.0  # GPU sessions only; CPU sessions spend no GPU quota
    # Assumed (VASTGPU_KAGGLE_WEEKLY_GPU_HOURS); `kaggle quota` shows the real one.
    kaggle_weekly_quota_hours: float
    # Closed rentals with billed costs read from vast.ai, and their total (GPU, storage and
    # bandwidth); the rest still show only the dph estimate.
    billed_count: int = 0
    billed_total: float = 0.0
