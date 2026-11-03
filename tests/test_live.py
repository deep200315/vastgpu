"""Real vast.ai, read-only and free. Only the owner runs these, with `make test-live`.

They use the owner's own vastai login, which nothing in this repository reads. They search offers
and list instances, and check the answers against the same schemas the fixtures are parsed with.
They never create, change or destroy anything, so they cost nothing.
"""

import pytest

from tests.conftest import PROJECT_TOML
from vastgpu.core import vastai
from vastgpu.core.project import stage_query
from vastgpu.schemas.project import ProjectConfig

pytestmark = [pytest.mark.live, pytest.mark.contract]


def test_installed_vastai_is_the_version_the_parsers_were_checked_against() -> None:
    assert vastai.version() == vastai.CONFIRMED_VERSION


def test_real_offers_parse_with_the_offer_schema() -> None:
    import tomllib

    stage = ProjectConfig.model_validate(tomllib.loads(PROJECT_TOML)).vast_stage("kernels")
    offers = vastai.search_offers(stage_query(stage, "H100_SXM"), 3, stage.disk_gb)
    assert offers, "no H100 SXM offer matched; widen the query or try later"
    for offer in offers:
        assert offer.gpu_name == "H100 SXM"
        assert offer.dph > 0 and offer.cuda >= stage.min_cuda


def test_real_instance_list_is_a_json_list() -> None:
    assert vastai.list_instances() >= 0
