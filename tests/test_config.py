"""vastai.toml validation: good and bad configs."""

import tomllib
from typing import Any

import pytest
from pydantic import ValidationError

from tests.conftest import PROJECT_TOML, Fake
from vastgpu.schemas.project import ProjectConfig


def base() -> dict[str, Any]:
    return tomllib.loads(PROJECT_TOML)


def with_stage(**changes: Any) -> dict[str, Any]:
    data = base()
    data["stage"][0].update(changes)
    return data


@pytest.mark.unit
def test_example_config_is_valid() -> None:
    config = ProjectConfig.model_validate(base())
    stage = config.vast_stage("kernels")
    assert config.label("kernels") == "p2-kernels"
    assert stage.gpu_names == ["H100_SXM"]
    assert stage.env == {"K4_EXAMPLE": "1"}
    assert config.extra_repos == []


@pytest.mark.parametrize(
    "image",
    [
        "nvidia/cuda:13.2.1-devel-ubuntu24.04",
        "nvcr.io/nvidia/pytorch:25.10-py3",
        "registry.example.com:5000/team/img:1.2",
        "vllm/vllm-openai@sha256:" + "a" * 64,
        "vllm/vllm-openai:v0.11.0@sha256:" + "0123456789abcdef" * 4,
        "img:latest@sha256:" + "b" * 64,
    ],
)
@pytest.mark.unit
def test_pinned_images_pass(image: str) -> None:
    ProjectConfig.model_validate(with_stage(image=image))


@pytest.mark.parametrize(
    "image",
    [
        "nvidia/cuda",
        "nvidia/cuda:latest",
        "registry.example.com:5000/team/img",
        "nvidia/cuda:",
        "vllm/vllm-openai@sha256:short",
        "vllm/vllm-openai@sha512:" + "a" * 64,
        "vllm/vllm-openai@sha256:" + "A" * 64,
    ],
)
@pytest.mark.unit
def test_unpinned_images_fail(image: str) -> None:
    with pytest.raises(ValidationError, match="image"):
        ProjectConfig.model_validate(with_stage(image=image))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "Kernels"}, "slug"),
        ({"name": "ker nels"}, "slug"),
        ({"num_gpus": 0}, "greater than 0"),
        ({"min_gpu_ram_gb": -1}, "greater than 0"),
        ({"min_cuda": 0}, "greater than 0"),
        ({"disk_gb": 0}, "greater than 0"),
        ({"max_hours": 0}, "greater than 0"),
        ({"gpu_names": []}, "at least 1"),
        ({"gpu_names": ["H100 SXM"]}, "underscores"),
        ({"results": ["/abs/path"]}, "relative"),
        ({"results": ["../up"]}, "relative"),
        ({"results": ["a/../../b"]}, "relative"),
        ({"results": ["results", "results"]}, "duplicates"),
        ({"extra_query": ["reliability > 0.98 verified=true"]}, "one `field op value`"),
        ({"extra_query": ["num_gpus=2"]}, "comes from the stage"),
        ({"extra_query": ["gpu_name=RTX_4090"]}, "comes from the stage"),
        ({"env": {"VASTGPU_DPH": "1"}}, "VASTGPU_"),
        ({"env": {"1BAD": "1"}}, "invalid"),
        ({"env": {"A": "{nope}"}}, "unknown placeholder"),
        ({"env": {"A": "{}"}}, "unknown placeholder"),
        ({"env": {"A": "{dph:.2f}"}}, "format specs"),
        ({"surprise": 1}, "Extra inputs"),
        ({"setup": ""}, "at least 1"),
    ],
)
@pytest.mark.unit
def test_bad_stage_fails(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ProjectConfig.model_validate(with_stage(**changes))


@pytest.mark.unit
def test_env_placeholders_are_allowed() -> None:
    env = {
        "TTC_GPU_COST_PER_HOUR": "{dph}",
        "TTC_GPU_COST_SOURCE": "vast.ai instance {instance_id} dph_total via vastgpu, {date}",
        "OTHER": "{offer_id} {label} {git_commit} {{literal}}",
    }
    ProjectConfig.model_validate(with_stage(env=env))


@pytest.mark.unit
def test_extra_query_allows_in_lists() -> None:
    ProjectConfig.model_validate(with_stage(extra_query=["geolocation in [SE,US]", "dph<3"]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"project": "P2"}, "slug"),
        ({"remote_dir": "workspace/p2"}, "absolute"),
        ({"remote_dir": "/"}, "/root"),
        ({"remote_dir": "/root"}, "/root"),
        ({"remote_dir": "/workspace/../root"}, "absolute"),
        ({"remote_dir": "/workspace/my dir"}, "absolute"),
        ({"stage": []}, "at least 1"),
        ({"unknown_top": 1}, "Extra inputs"),
    ],
)
@pytest.mark.unit
def test_bad_project_fails(changes: dict[str, Any], message: str) -> None:
    data = base()
    data.update(changes)
    with pytest.raises(ValidationError, match=message):
        ProjectConfig.model_validate(data)


@pytest.mark.unit
def test_stage_names_must_be_unique() -> None:
    data = base()
    data["stage"].append(dict(data["stage"][0]))
    with pytest.raises(ValidationError, match="unique"):
        ProjectConfig.model_validate(data)


@pytest.mark.unit
def test_extra_repos_parse_and_validate() -> None:
    data = base()
    data["extra_repo"] = [
        {"path": "../02-one-kernel-four-ways", "remote_dir": "/workspace/02-one-kernel-four-ways"}
    ]
    config = ProjectConfig.model_validate(data)
    assert config.extra_repos[0].name == "02-one-kernel-four-ways"

    for bad, message in [
        ({"path": "/abs/repo", "remote_dir": "/workspace/x"}, "relative"),
        ({"path": "..", "remote_dir": "/workspace/x"}, "plain directory name"),
        ({"path": "../x", "remote_dir": "/root"}, "/root"),
        ({"path": "../x", "remote_dir": "/workspace/p2"}, "unique"),
        ({"path": "../x", "remote_dir": "/workspace/x", "branch": "main"}, "Extra inputs"),
    ]:
        data["extra_repo"] = [bad]
        with pytest.raises(ValidationError, match=message):
            ProjectConfig.model_validate(data)

    data["extra_repo"] = [
        {"path": "../a/x", "remote_dir": "/workspace/x1"},
        {"path": "../b/x", "remote_dir": "/workspace/x2"},
    ]
    with pytest.raises(ValidationError, match="directory names must be unique"):
        ProjectConfig.model_validate(data)


@pytest.mark.integration
def test_check_command_reports_invalid_toml(fake: Fake) -> None:
    fake.write_toml(PROJECT_TOML.replace("cuda:13.2.1-devel-ubuntu24.04", "cuda:latest"))
    result = fake.invoke("check")
    assert result.exit_code == 1
    assert "FAIL" in result.output and ":latest" in result.output
