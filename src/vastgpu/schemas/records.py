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
    dph: float | None = None  # real dph_total, once read back from the instance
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


LedgerRecord = Annotated[UpRecord | DownRecord, Field(discriminator="kind")]
LEDGER_RECORD: TypeAdapter[UpRecord | DownRecord] = TypeAdapter(LedgerRecord)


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


class LedgerSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rentals: list[Rental]
    closed_hours: float
    closed_cost: float
    open_count: int
    open_cost_so_far: float
