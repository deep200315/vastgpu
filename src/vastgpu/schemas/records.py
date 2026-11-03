"""vastgpu's own records: the per-label state file and the append-only ledger."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter


class InstanceState(BaseModel):
    """`instances/<label>.json`: the instance this project+stage currently rents."""

    model_config = ConfigDict(extra="forbid", frozen=True)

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
    dph: float | None = None  # real dph_total, once read back from the instance
    # When the watchdog destroys the instance, read from its log once it armed.
    deadline_utc: AwareDatetime | None = None
    git_commit: str | None = None  # set by push
    extra_commits: dict[str, str] = Field(default_factory=dict)  # repo dir name -> sha


class UpRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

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


class DownRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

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


class KaggleRunState(BaseModel):
    """`kaggle/<label>.json`: the Kaggle kernel run `push` started and `pull` has not closed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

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


class KaggleRecord(BaseModel):
    """One Kaggle kernel run, written by `pull`. Free in dollars; it spends GPU quota."""

    model_config = ConfigDict(extra="forbid", frozen=True)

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


LedgerRecord = Annotated[UpRecord | DownRecord | KaggleRecord, Field(discriminator="kind")]
LEDGER_RECORD: TypeAdapter[UpRecord | DownRecord | KaggleRecord] = TypeAdapter(LedgerRecord)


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
    cost: float  # so far, for an open rental
    open: bool
    pair: str | None = None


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
