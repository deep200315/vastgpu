"""Shapes of `vastai ... --raw` output that vastgpu relies on.

Offers and instances ignore extra fields but require their key fields. Where
vast.ai's docs disagree on a name, both are accepted (VASTAI.md): `dph_total`
or `dph` for the price, `actual_status` or `status` for the state. `strict`
stops "12" or true from passing as a number.
"""

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class Offer(BaseModel):
    """One row of `vastai search offers --raw` (vastai 1.10.0 cli/commands/offers.py:195-198
    returns the API's `offers` list as is; field names from cli/display.py:58-84 and the
    search-offers API example at docs.vast.ai/api-reference/search/search-offers)."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    id: int
    gpu_name: str  # with spaces, e.g. "H100 SXM"
    num_gpus: int
    gpu_ram: float  # MB per GPU (display.py:69 divides by 1000; the query takes GB)
    disk_space: float  # GB
    # docs.vast.ai/cli/reference/search-offers lists `dph`; the API returns `dph_total`.
    dph: float = Field(ge=0, validation_alias=AliasChoices("dph_total", "dph"))
    # The query field `cuda_vers` is an alias of `cuda_max_good` (api/query.py:168-169).
    cuda: float = Field(validation_alias=AliasChoices("cuda_max_good", "cuda_vers"))
    reliability: float | None = Field(
        default=None, validation_alias=AliasChoices("reliability", "reliability2")
    )
    geolocation: str | None = None
    # "is the machine a VM instance" (offers.py:123): it can run a vastai/kvm image as a VM.
    vms_enabled: bool | None = None
    # Bandwidth, $ per GB, billed on top of dph (the invoices' "download charge" and "upload
    # charge" lines; a real RTX 4090 run, 2026-11-03, paid $0.135 for 3.45 GB down).
    inet_down_cost: float | None = Field(default=None, ge=0)
    inet_up_cost: float | None = Field(default=None, ge=0)


class Instance(BaseModel):
    """`vastai show instance <id> --raw` (instances.py:47-58 returns the API's `instances`
    object; fields from docs.vast.ai/api-reference/instances/show-instance)."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    id: int
    # Required, but null while the instance is being provisioned (show-instance docs).
    status: str | None = Field(validation_alias=AliasChoices("actual_status", "status"))
    dph: float = Field(ge=0, validation_alias=AliasChoices("dph_total", "dph"))
    label: str | None = None
    # "unloaded (released on destroy)" per the show-instance docs.
    cur_state: str | None = None
    # The machine's GPU, as offers report it; checked after renting an offer that a search did
    # not show (vast.ai samples offers differently on every search).
    gpu_name: str | None = None
    num_gpus: int | None = None


class CreateResult(BaseModel):
    """`vastai create instance --raw`: {'success': True, 'new_contract': 7835610}
    (docs.vast.ai/cli/reference/create-instance, "Return value")."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    success: Literal[True]
    new_contract: int = Field(gt=0)


class DestroyResult(BaseModel):
    """`DELETE /instances/{id}/` body (docs.vast.ai/api-reference/instances/destroy-instance)."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    success: Literal[True]


class InvoiceLine(BaseModel):
    """One row of `vastai show invoices --only_charges --raw` (vastai 1.10.0 billing.py:298-337
    returns the API's `invoices` rows as they are; columns in display.py:334-341, plus
    `instance_id`). Seen in a read-only call on 2026-11-03: the numbers are strings, and each
    instance has one line per UTC day and kind, described as "Instance <id> GPU  charge: hours
    * $/hr", "... storage charge: hours * $/hr", "... download charge" (GB x $/GB) and "...
    upload charge". The command is deprecated in favour of `show invoices-v1`, whose rows
    nest; vastgpu pins 1.10.0, where it works."""

    model_config = ConfigDict(extra="ignore", frozen=True)  # not strict: numbers are strings

    instance_id: int | None = None
    type: str  # "charge" or "payment"
    description: str
    quantity: float
    rate: float | None = None
    amount: float
    timestamp: float  # the start of the UTC day the line covers
