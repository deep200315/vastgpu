"""The search query for a stage, offer parsing for both field names, refusal of unknown shapes."""

import tomllib

import pytest

from tests.conftest import FIXTURES, PROJECT_TOML, Fake
from vastgpu.core import vastai
from vastgpu.core.project import offer_problems, stage_query
from vastgpu.core.vastai import Output, VastaiError
from vastgpu.schemas.project import ProjectConfig

STAGE = ProjectConfig.model_validate(tomllib.loads(PROJECT_TOML)).vast_stage("kernels")


def fixture(name: str) -> Output:
    return Output((FIXTURES / name).read_text(), "")


@pytest.mark.unit
def test_query_for_stage() -> None:
    assert stage_query(STAGE, "H100_SXM") == (
        "num_gpus=1 gpu_name=H100_SXM gpu_ram>=80 disk_space>=80 cuda_vers>=13 "
        "reliability>0.98 verified=true rentable=true"
    )
    assert "gpu_name" not in stage_query(STAGE, None)


@pytest.mark.unit
def test_a_cuda_floor_below_12_is_checked_here_not_in_the_search() -> None:
    """vast.ai's search returns no offers for cuda_vers>=11.0 (or 9.0, 10.0), though every
    offer it lists has CUDA 12.2 or more (measured 2026-11-03; see SEARCH_CUDA_FLOOR)."""
    old = STAGE.model_copy(update={"min_cuda": 11.8})
    assert "cuda_vers" not in stage_query(old, "H100_SXM")
    assert "cuda_vers>=12 " in stage_query(STAGE.model_copy(update={"min_cuda": 12.0}), None)
    offer = vastai.parse_offers(fixture("synthetic_offers_dph_total.json"))[0]
    assert offer_problems(old, offer.model_copy(update={"cuda": 11.5}), None) == [
        "CUDA 11.5 < 11.8"
    ]
    assert offer_problems(old, offer.model_copy(update={"cuda": 12.4}), None) == []


@pytest.mark.unit
@pytest.mark.contract
def test_offers_with_dph_total_and_cuda_max_good() -> None:
    offers = vastai.parse_offers(fixture("synthetic_offers_dph_total.json"))
    assert [(o.id, o.dph, o.cuda, o.gpu_ram) for o in offers] == [
        (1001, 2.1, 13.2, 81559),
        (1002, 2.6, 13.0, 81559),
    ]
    assert offers[0].geolocation == "Sweden, SE"


@pytest.mark.unit
@pytest.mark.contract
def test_offers_with_dph_and_cuda_vers() -> None:
    (offer,) = vastai.parse_offers(fixture("synthetic_offers_dph.json"))
    assert (offer.id, offer.dph, offer.cuda, offer.reliability) == (2001, 1.9, 13.1, 0.991)


@pytest.mark.unit
@pytest.mark.contract
def test_empty_json_list_is_a_real_empty_answer() -> None:
    assert vastai.parse_offers(fixture("synthetic_offers_empty.json")) == []


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("synthetic_offers_missing_price.json", "dph"),
        ("synthetic_offers_missing_id.json", "id"),
        ("synthetic_offers_wrong_type.json", "valid integer"),
        ("synthetic_offers_wrapped.json", "expected a JSON list"),
        ("synthetic_offers_not_json.txt", "expected JSON"),
        ("synthetic_error_401.json", "expected a JSON list"),
    ],
)
@pytest.mark.unit
@pytest.mark.contract
def test_unknown_offer_shapes_are_refused(name: str, message: str) -> None:
    with pytest.raises(VastaiError, match=message):
        vastai.parse_offers(fixture(name))


@pytest.mark.unit
@pytest.mark.contract
def test_nothing_on_stdout_is_refused() -> None:
    with pytest.raises(VastaiError, match="expected JSON"):
        vastai.parse_offers(Output("", ""))


@pytest.mark.unit
@pytest.mark.contract
def test_instance_both_field_names() -> None:
    a = vastai.parse_instance(fixture("synthetic_instance_running.json"))
    b = vastai.parse_instance(fixture("synthetic_instance_running_doc_names.json"))
    c = vastai.parse_instance(fixture("synthetic_instance_provisioning_doc_names.json"))
    assert a is not None and b is not None and c is not None
    assert (a.status, a.dph) == (b.status, b.dph) == ("running", 2.1)
    assert c.status is None
    assert vastai.parse_instance(fixture("synthetic_instance_gone.json")) is None
    with pytest.raises(VastaiError, match="dph"):
        vastai.parse_instance(fixture("synthetic_instance_no_price.json"))
    with pytest.raises(VastaiError, match="expected JSON"):
        vastai.parse_instance(Output("Instance 1 not found or no longer exists.\n", ""))


@pytest.mark.unit
def test_offer_problems() -> None:
    (good, pricey) = vastai.parse_offers(fixture("synthetic_offers_dph_total.json"))
    assert offer_problems(STAGE, good, max_dph=2.5) == []
    assert offer_problems(STAGE, pricey, max_dph=2.5) == ["$2.6000/h is above --max-dph $2.5000/h"]
    small = good.model_copy(update={"gpu_ram": 40960, "gpu_name": "A100 PCIE", "cuda": 12.8})
    assert len(offer_problems(STAGE, small, max_dph=None)) == 3


@pytest.mark.integration
def test_offers_command_runs_one_search_per_gpu_name(fake: Fake) -> None:
    fake.write_toml(PROJECT_TOML.replace('["H100_SXM"]', '["H100_SXM", "H200"]'))
    result = fake.invoke("offers", "--stage", "kernels", "--limit", "3")
    assert result.exit_code == 0, result.output
    searches = fake.calls_named("search", "offers")
    assert searches == [
        ["search", "offers", stage_query(STAGE, "H100_SXM"), "-o", "dph", "--limit", "3",
         "--storage", "80", "--raw"],
        ["search", "offers", stage_query(STAGE, "H200"), "-o", "dph", "--limit", "3",
         "--storage", "80", "--raw"],
    ]  # fmt: skip
    lines = result.output.splitlines()
    assert "1001" in lines[1] and "2.1000" in lines[1] and "Sweden, SE" in lines[1]
    assert len([line for line in lines if "H100 SXM" in line]) == 3  # limit across both searches


@pytest.mark.integration
@pytest.mark.contract
def test_offers_command_fails_loudly_on_error_object(fake: Fake) -> None:
    fake.scenario(stderr={"search offers": "synthetic_error_401.json"})
    result = fake.invoke("offers", "--stage", "kernels")
    assert result.exit_code == 1
    assert "HTTP 401" in result.output
    assert "no offers" not in result.output


@pytest.mark.integration
def test_offers_command_unknown_stage(fake: Fake) -> None:
    result = fake.invoke("offers", "--stage", "nope")
    assert result.exit_code == 1
    assert "no stage 'nope'" in result.output
