"""The project config, `<project>/gpu/vastai.toml`."""

import re
import string
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# vast.ai gpu_name values with underscores for spaces, e.g. H100_SXM, RTX_4090.
GPU_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REMOTE_DIR = re.compile(r"^/[A-Za-z0-9._/-]+$")
REPO_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
# One `field op value` term for `vastai search offers`.
QUERY_TERM = re.compile(
    r"^[a-z0-9_]+(\s*(==|!=|<=|>=|=|<|>)\s*[^\s\[\]]+|\s+(in|notin)\s+\[[^\]]+\])$"
)
# Fields vastgpu sets from the stage; extra_query must not override them.
RESERVED_QUERY_FIELDS = {
    "id",
    "num_gpus",
    "gpu_name",
    "gpu_ram",
    "disk_space",
    "cuda_vers",
    "cuda_max_good",
    "vms_enabled",
    "inet_down_cost",
    "inet_up_cost",
}
# "All VM templates must use one of these images": docker.io/vastai/kvm:<tag>
# (docs.vast.ai/documentation/instances/virtual-machines, read 2026-11-03).
KVM_IMAGE = re.compile(r"^(docker\.io/)?vastai/kvm:")
# Placeholders `run` fills in stage env values.
ENV_PLACEHOLDERS = frozenset(
    {"dph", "instance_id", "offer_id", "label", "git_commit", "date", "image", "gpu_name"}
)

PositiveFloat = Annotated[float, Field(gt=0)]
PositiveInt = Annotated[int, Field(gt=0)]


def check_image_pinned(image: str) -> str:
    """Accept `repo:tag` (tag not `latest`) or `repo[:tag]@sha256:<64 hex>`."""
    ref, _, digest = image.partition("@")
    if digest:
        if not DIGEST.match(digest):
            raise ValueError(f"image {image!r}: digest must be sha256:<64 lowercase hex>")
        return image
    # The tag is after the last ':' of the last path part (a ':' earlier is a registry port).
    last = ref.rsplit("/", 1)[-1]
    if ":" not in last:
        raise ValueError(f"image {image!r} has no tag; pin a version tag or a digest")
    if last.rsplit(":", 1)[1] in ("", "latest"):
        raise ValueError(f"image {image!r} uses :latest; pin a version tag or a digest")
    return image


def check_remote_dir(value: str) -> str:
    path = PurePosixPath(value)
    if str(path) in ("/", "/root"):
        raise ValueError("remote_dir must not be / or /root (vast.ai copy warns against both)")
    if not REMOTE_DIR.match(value) or ".." in path.parts:
        raise ValueError(f"remote_dir {value!r} must be an absolute path without '..' or spaces")
    return str(path)


def env_placeholders(value: str) -> set[str]:
    """The placeholder names in an env value; raise on anything other than {name}."""
    names = set()
    for _, name, spec, conversion in string.Formatter().parse(value):
        if name is None:
            continue
        if spec or conversion:
            raise ValueError(f"env value {value!r}: use plain {{{name}}}, without format specs")
        names.add(name)
    return names


def check_stage_name(v: str) -> str:
    if not SLUG.match(v):
        raise ValueError(f"stage name {v!r} must be a slug (a-z, 0-9, '-')")
    return v


def check_results(v: list[str]) -> list[str]:
    for item in v:
        path = PurePosixPath(item)
        if not item or path.is_absolute() or ".." in path.parts or str(path) == ".":
            raise ValueError(f"results path {item!r} must be relative and without '..'")
        if ":" in item:
            raise ValueError(f"results path {item!r} must not contain ':'")
    if len(set(v)) != len(v):
        raise ValueError("results has duplicates")
    return v


def check_env(v: dict[str, str]) -> dict[str, str]:
    for key, value in v.items():
        if not ENV_NAME.match(key) or key.startswith("VASTGPU_"):
            raise ValueError(f"env name {key!r} is invalid or uses the reserved VASTGPU_ prefix")
        unknown = env_placeholders(value) - ENV_PLACEHOLDERS
        if unknown:
            allowed = ", ".join(f"{{{p}}}" for p in sorted(ENV_PLACEHOLDERS))
            raise ValueError(f"env {key}: unknown placeholder(s) {sorted(unknown)}; use {allowed}")
    return v


class _StageChecks(BaseModel):
    """Name, results and env rules every backend's stage shares."""

    @field_validator("name", check_fields=False)
    @classmethod
    def _name(cls, v: str) -> str:
        return check_stage_name(v)

    @field_validator("results", check_fields=False)
    @classmethod
    def _results(cls, v: list[str]) -> list[str]:
        return check_results(v)

    @field_validator("env", check_fields=False)
    @classmethod
    def _env(cls, v: dict[str, str]) -> dict[str, str]:
        return check_env(v)


class Stage(_StageChecks):
    """A stage rented on vast.ai (`backend = "vast"`, the default)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = Field(min_length=1)
    backend: Literal["vast"] = "vast"
    gpu_names: list[str] = Field(min_length=1)
    num_gpus: PositiveInt
    min_gpu_ram_gb: PositiveFloat
    min_cuda: PositiveFloat
    disk_gb: PositiveInt
    image: str
    setup: str = Field(min_length=1)
    run: str = Field(min_length=1)
    results: list[str] = Field(default_factory=list)
    max_hours: PositiveFloat
    extra_query: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    # true: a KVM virtual machine instead of a Docker container, for workloads that need
    # Docker, systemd or similar inside the instance (searches add vms_enabled=true; SSH is
    # the only way in). false: a container on a machine that is not set up for VMs (searches
    # add vms_enabled=false). Unset: either kind of machine.
    vm: bool | None = None
    # Who destroys the instance at max_hours. "instance": the onstart watchdog inside it (a VM's
    # needs the owner's destroy-only key). "mac": a detached process on this Mac with the owner's
    # own vastai login, for vm stages only; the instance is then protected only while this Mac
    # is on and online (core/mac_watchdog.py).
    watchdog: Literal["instance", "mac"] = "instance"
    # Bandwidth is billed per GB on top of dph, at each host's own price (inet_down_cost /
    # inet_up_cost in offers): a real RTX 4090 run paid $0.61 in bandwidth against $0.14 of GPU
    # time. What the stage expects to move (images, wheels, models in; results out) prices it
    # into each offer's estimate, which `--cheapest` ranks by; a cap ($ per GB) refuses dearer
    # hosts outright.
    expected_download_gb: Annotated[float, Field(ge=0)] = 0.0
    expected_upload_gb: Annotated[float, Field(ge=0)] = 0.0
    max_inet_down_cost: PositiveFloat | None = None
    max_inet_up_cost: PositiveFloat | None = None

    @field_validator("gpu_names")
    @classmethod
    def _gpu_names(cls, v: list[str]) -> list[str]:
        for name in v:
            if not GPU_NAME.match(name):
                raise ValueError(f"gpu name {name!r}: use vast.ai names with underscores")
        if len(set(v)) != len(v):
            raise ValueError("gpu_names has duplicates")
        return v

    @field_validator("image")
    @classmethod
    def _image(cls, v: str) -> str:
        return check_image_pinned(v)

    @field_validator("extra_query")
    @classmethod
    def _extra_query(cls, v: list[str]) -> list[str]:
        for term in v:
            if not QUERY_TERM.match(term):
                raise ValueError(f"extra_query term {term!r} is not one `field op value`")
            field = re.split(r"[\s=!<>]", term, maxsplit=1)[0]
            if field in RESERVED_QUERY_FIELDS:
                raise ValueError(f"extra_query must not set {field!r}; it comes from the stage")
        return v

    @model_validator(mode="after")
    def _vm_image(self) -> "Stage":
        kvm = bool(KVM_IMAGE.match(self.image))
        if self.vm and not kvm:
            raise ValueError(
                f"stage {self.name}: a vm stage needs a docker.io/vastai/kvm:<tag> image "
                f"(vast.ai VMs boot only from those), not {self.image!r}"
            )
        if kvm and not self.vm:
            raise ValueError(f"stage {self.name}: {self.image!r} is a VM image; set vm = true")
        if self.watchdog == "mac" and not self.vm:
            raise ValueError(
                f'stage {self.name}: watchdog = "mac" is for vm stages; a container\'s own '
                f"watchdog destroys it with the key vast.ai gives every container"
            )
        return self


# kaggle-cli docs/kernels.md, "Accelerators available as of Sep 2026" (GPU ones only; the TPU
# shapes need other code). NvidiaTeslaT4 is "GPU T4 x2", Kaggle's default GPU.
KAGGLE_GPU_SHAPES = (
    "NvidiaTeslaT4",
    "NvidiaL4",
    "NvidiaL4X1",
    "NvidiaTeslaA100",
    "NvidiaH100",
    "NvidiaRtxPro6000",
)


# kernel-metadata.json's dataset_sources ("username/dataset-slug") and kernel_sources
# ("username/kernel-slug"), kaggle-cli docs/kernels_metadata.md.
KAGGLE_REF = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_-]+$")
CPU_SHAPE = "cpu"


class KaggleStage(_StageChecks):
    """A stage run as a private Kaggle script kernel (`backend = "kaggle"`), free within the
    account's weekly GPU quota. The code goes up as a private dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = Field(min_length=1)
    backend: Literal["kaggle"]
    # A GPU shape, or "cpu" for a CPU-only session (enable_gpu false, no shape), which spends
    # no GPU quota: for data preparation.
    machine_shape: Literal[KAGGLE_GPU_SHAPES + (CPU_SHAPE,)]  # type: ignore[valid-type]
    # Stated explicitly: kaggle-cli's code defaults it to true, its docs say false. Installing
    # a project with uv needs it.
    enable_internet: bool
    timeout_hours: PositiveFloat  # `kaggle kernels push --timeout`, in seconds there
    setup: str = Field(min_length=1)
    run: str = Field(min_length=1)
    results: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    # Run locally in the project dir after a successful pull, e.g. a runlog import or check.
    after_pull: str | None = None
    # More inputs mounted under /kaggle/input next to the code: datasets ("owner/slug", e.g.
    # audio prepared once in a CPU session) and earlier kernels' output ("owner/kernel-slug",
    # e.g. a checkpoint to resume from; a stage's kernel is owner/vastgpu-<project>-<stage>).
    datasets: list[str] = Field(default_factory=list)
    kernel_sources: list[str] = Field(default_factory=list)

    @field_validator("datasets", "kernel_sources")
    @classmethod
    def _refs(cls, v: list[str]) -> list[str]:
        for ref in v:
            if not KAGGLE_REF.match(ref):
                raise ValueError(f"{ref!r} must be owner/slug")
        if len(set(v)) != len(v):
            raise ValueError(f"duplicates in {v}")
        return v

    @property
    def gpu(self) -> bool:
        return bool(self.machine_shape != CPU_SHAPE)


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str  # the vast.ai stage that serves, e.g. vLLM on 127.0.0.1:<port>
    runner: str  # the vast.ai stage that runs the job against it
    # The model box's 127.0.0.1:<port>, forwarded over ssh to the runner's 127.0.0.1:<port>.
    port: Annotated[int, Field(ge=1, le=65535)] = 8000


class PairStage(_StageChecks):
    """Two vast.ai stages rented together (`pair = { model = ..., runner = ... }`): run-all
    rents both, runs the model's setup and run, then the runner's with an ssh tunnel to the
    model, pulls both and destroys both. Each side is an ordinary stage with its own filters,
    image, vm flag, setup, run, results and max_hours."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = Field(min_length=1)
    backend: Literal["pair"]
    pair: Pair


AnyStage = Annotated[Stage | KaggleStage | PairStage, Field(discriminator="backend")]


class ExtraRepo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str  # a local git repo, relative to the project dir
    remote_dir: str

    @field_validator("path")
    @classmethod
    def _path(cls, v: str) -> str:
        if not v or PurePosixPath(v).is_absolute():
            raise ValueError(f"extra_repo path {v!r} must be relative to the project dir")
        if not REPO_NAME.match(PurePosixPath(v).name) or PurePosixPath(v).name == "..":
            raise ValueError(f"extra_repo path {v!r} must end in a plain directory name")
        return v

    @field_validator("remote_dir")
    @classmethod
    def _remote_dir(cls, v: str) -> str:
        return check_remote_dir(v)

    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name


def _check_pair(stage: PairStage, by_name: dict[str, Stage | KaggleStage | PairStage]) -> None:
    sides = (stage.pair.model, stage.pair.runner)
    if sides[0] == sides[1]:
        raise ValueError(f"pair {stage.name}: model and runner must be two stages")
    found = []
    for side in sides:
        sub = by_name.get(side)
        if not isinstance(sub, Stage):
            raise ValueError(f"pair {stage.name}: {side!r} must name a vast.ai stage in this file")
        found.append(sub)
    shared = set(found[0].results) & set(found[1].results)
    if shared:
        raise ValueError(
            f"pair {stage.name}: both sides list results {sorted(shared)}; each pulls into the "
            f"same project dir, so give them different paths"
        )


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    project: str
    remote_dir: str
    stages: list[AnyStage] = Field(alias="stage", min_length=1)
    extra_repos: list[ExtraRepo] = Field(alias="extra_repo", default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _default_backend(cls, data: Any) -> Any:
        """A stage without `backend` is a vast.ai stage, as before backends existed, or a
        paired stage when it declares `pair`."""
        if isinstance(data, dict):
            for key in ("stage", "stages"):
                if isinstance(data.get(key), list):
                    data = {
                        **data,
                        key: [
                            {"backend": "pair" if "pair" in s else "vast", **s}
                            if isinstance(s, dict)
                            else s
                            for s in data[key]
                        ],
                    }
        return data

    @field_validator("project")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not SLUG.match(v):
            raise ValueError(f"project {v!r} must be a slug (a-z, 0-9, '-')")
        return v

    @field_validator("remote_dir")
    @classmethod
    def _remote_dir(cls, v: str) -> str:
        return check_remote_dir(v)

    @model_validator(mode="after")
    def _unique(self) -> "ProjectConfig":
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        repo_names = [r.name for r in self.extra_repos]
        if len(set(repo_names)) != len(repo_names):
            raise ValueError(f"extra_repo directory names must be unique, got {repo_names}")
        dirs = [self.remote_dir, *(r.remote_dir for r in self.extra_repos)]
        if len(set(dirs)) != len(dirs):
            raise ValueError(f"remote_dir values must be unique, got {dirs}")
        by_name = {s.name: s for s in self.stages}
        for stage in self.stages:
            if isinstance(stage, PairStage):
                _check_pair(stage, by_name)
        return self

    def stage(self, name: str) -> Stage | KaggleStage | PairStage:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)

    def vast_stage(self, name: str) -> Stage:
        stage = self.stage(name)
        if not isinstance(stage, Stage):
            raise TypeError(f"stage {name!r} runs on {stage.backend}, not vast.ai")
        return stage

    def label(self, stage: str) -> str:
        return f"{self.project}-{stage}"
