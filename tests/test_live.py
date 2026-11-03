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


def test_real_search_cuda_and_vm_terms_behave_as_vastgpu_assumes() -> None:
    """What 0.8.0 relies on (measured 2026-11-03): a cuda_vers threshold of 12 or more filters
    correctly; below 12 the search returns nothing, so vastgpu leaves it out; vms_enabled=false
    and =true each return only their kind of machine."""
    base = "num_gpus=1 gpu_name=RTX_4090 rentable=true"
    every = vastai.search_offers(base, 1000, 30)
    assert every, "no RTX 4090 offer listed; try later"
    for floor in (12.0, 12.8, 13.0):
        found = vastai.search_offers(f"{base} cuda_vers>={floor:g}", 1000, 30)
        assert all(o.cuda >= floor for o in found)
    if min(o.cuda for o in every) >= 11.0:
        assert vastai.search_offers(f"{base} cuda_vers>=11.0", 1000, 30) == [], (
            "vast.ai now answers cuda_vers>=11.0: SEARCH_CUDA_FLOOR may no longer be needed"
        )
    for wanted in (False, True):
        found = vastai.search_offers(f"{base} vms_enabled={str(wanted).lower()}", 1000, 30)
        assert all(o.vms_enabled is wanted for o in found)
