"""Loading vastai.toml, building search queries, checking offers, filling env templates."""

import tomllib
from pathlib import Path

from pydantic import ValidationError

from vastgpu.core.vastai import VastgpuError
from vastgpu.schemas.project import KaggleStage, PairStage, ProjectConfig, Stage
from vastgpu.schemas.vast import Offer

CONFIG_PATH = Path("gpu") / "vastai.toml"
# `vastai search offers` multiplies gpu_ram by 1000 to send MB (api/query.py:177-180), and offers
# report gpu_ram in MB (cli/display.py:69; "gpu_ram in CLI = GB; in REST API = MB" in the API docs).
MB_PER_GB = 1000


def load_project(project_dir: Path) -> ProjectConfig:
    path = project_dir / CONFIG_PATH
    if not path.is_file():
        raise VastgpuError(f"{path} not found")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise VastgpuError(f"{path} is not valid TOML: {e}") from None
    try:
        return ProjectConfig.model_validate(data)
    except ValidationError as e:
        raise VastgpuError(f"{path} is invalid:\n{e}") from None


def get_any_stage(config: ProjectConfig, name: str) -> Stage | KaggleStage | PairStage:
    try:
        return config.stage(name)
    except KeyError:
        names = ", ".join(s.name for s in config.stages)
        raise VastgpuError(f"no stage {name!r} in vastai.toml (stages: {names})") from None


def get_stage(config: ProjectConfig, name: str) -> Stage:
    """A vast.ai stage; a Kaggle stage is refused with the commands it does take."""
    stage = get_any_stage(config, name)
    if isinstance(stage, KaggleStage):
        raise VastgpuError(
            f"stage {name!r} runs on Kaggle: use push, status, pull or run-all, "
            f"not the vast.ai commands"
        )
    if isinstance(stage, PairStage):
        raise VastgpuError(
            f"stage {name!r} pairs {stage.pair.model} and {stage.pair.runner}: use run-all or "
            f"down on it, or any command on one side's own stage"
        )
    return stage


def get_pair(config: ProjectConfig, name: str) -> tuple[PairStage, Stage, Stage]:
    """A paired stage with its model and runner stages."""
    stage = get_any_stage(config, name)
    if not isinstance(stage, PairStage):
        raise VastgpuError(f"stage {name!r} is not a paired stage")
    return stage, get_stage(config, stage.pair.model), get_stage(config, stage.pair.runner)


def _num(x: float) -> str:
    return f"{x:g}"


def stage_query(stage: Stage, gpu_name: str | None) -> str:
    """The `vastai search offers` query for a stage, one gpu_name at a time.

    Field names and units: docs.vast.ai/cli/reference/search-offers ("gpu_ram: per GPU RAM in
    GB", "disk_space: in GB", "cuda_vers: machine max supported cuda version").
    """
    terms = [f"num_gpus={stage.num_gpus}"]
    if gpu_name is not None:
        terms.append(f"gpu_name={gpu_name}")
    terms += [
        f"gpu_ram>={_num(stage.min_gpu_ram_gb)}",
        f"disk_space>={stage.disk_gb}",
        f"cuda_vers>={_num(stage.min_cuda)}",
        *(["vms_enabled=true"] if stage.vm else []),
        *stage.extra_query,
    ]
    return " ".join(terms)


def offer_problems(stage: Stage, offer: Offer, max_dph: float | None) -> list[str]:
    """Why an offer does not fit the stage (empty when it fits)."""
    # The CLI turns underscores into spaces before sending gpu_name (api/query.py:371-372).
    names = {n.replace("_", " ") for n in stage.gpu_names}
    problems = []
    if offer.gpu_name not in names:
        problems.append(f"gpu {offer.gpu_name!r} is not one of {sorted(names)}")
    if offer.num_gpus != stage.num_gpus:
        problems.append(f"num_gpus {offer.num_gpus} != {stage.num_gpus}")
    if offer.gpu_ram < stage.min_gpu_ram_gb * MB_PER_GB:
        problems.append(f"gpu_ram {offer.gpu_ram:g} MB < {stage.min_gpu_ram_gb:g} GB")
    if offer.cuda < stage.min_cuda:
        problems.append(f"CUDA {offer.cuda:g} < {stage.min_cuda:g}")
    if offer.disk_space < stage.disk_gb:
        problems.append(f"disk_space {offer.disk_space:g} GB < {stage.disk_gb} GB")
    if stage.vm and offer.vms_enabled is not True:
        problems.append("the machine does not run VMs (vms_enabled is not true)")
    if max_dph is not None and offer.dph > max_dph:
        problems.append(f"${offer.dph:.4f}/h is above --max-dph ${max_dph:.4f}/h")
    return problems


def fill_env(stage: Stage | KaggleStage, values: dict[str, str]) -> dict[str, str]:
    """Fill {dph}, {instance_id}, ... in stage env values (names checked by the config)."""
    return {key: value.format_map(values) for key, value in stage.env.items()}
