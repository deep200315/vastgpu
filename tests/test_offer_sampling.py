"""vast.ai returns a different sample of offer ids on every search (2026-11-03: two identical
searches 1 s apart shared 19 of 39 ids). An offer missing from a re-check is still rented:
create refuses a gone one, and the instance's real price and GPU are checked before anything
runs. --cheapest picks the cheapest fitting offer at rent time instead of a stale id."""

import pytest

from tests.conftest import INSTANCE_ID, Fake
from vastgpu.core import vastai

STAGE = ("--stage", "kernels")
DESTROY = ["destroy", "instance", str(INSTANCE_ID), "-y", "--raw"]


@pytest.mark.integration
def test_an_offer_missing_from_the_sample_is_rented_and_its_gpu_checked(fake: Fake) -> None:
    fake.scenario(search_missing=[1001])
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert "offer 1001 is not in this search's sample" in result.output
    assert "cost ceiling: $2.5000/h (--max-dph) x 3 h = $7.50" in result.output
    assert fake.calls_named("create", "instance")[0][2] == "1001"
    (up,) = fake.ledger_lines()
    assert (up["gpu_name"], up["num_gpus"], up["dph"]) == ("H100 SXM", 1, 2.1)  # from the instance
    assert fake.calls_named("destroy") == []


@pytest.mark.integration
def test_an_unseen_offer_on_another_gpu_is_destroyed_at_once(fake: Fake) -> None:
    fake.scenario(
        search_missing=[1001],
        show=["synthetic_instance_wrong_gpu.json"],
    )
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 1
    assert "instance is 1x A100 SXM4, not 1x of ['H100 SXM']" in result.output
    assert fake.calls_named("destroy") == [DESTROY]
    up, down = fake.ledger_lines()  # the real price is still recorded, then closed
    assert (up["kind"], down["kind"]) == ("up", "down")
    assert "not 1x of ['H100 SXM']" in down["reason"]


@pytest.mark.integration
def test_an_unseen_offer_above_max_dph_is_destroyed_at_once(fake: Fake) -> None:
    fake.scenario(search_missing=[1001])
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.0", "--yes")
    assert result.exit_code == 1
    assert "real dph $2.1000/h is above --max-dph $2.0000/h" in result.output
    assert fake.calls_named("destroy") == [DESTROY]


@pytest.mark.integration
def test_an_instance_without_gpu_fields_is_kept_with_a_warning(fake: Fake) -> None:
    fake.scenario(search_missing=[1001], show=["synthetic_instance_no_gpu_info.json"])
    result = fake.invoke("up", *STAGE, "--offer", "1001", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert "does not report its GPU, so it could not be checked" in result.output


@pytest.mark.integration
def test_cheapest_rents_the_cheapest_offer_that_fits(fake: Fake) -> None:
    fake.scenario(search="synthetic_offers_three.json")
    result = fake.invoke("up", *STAGE, "--cheapest", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    # 1003 is cheaper but has 40 GB, below the stage's 80 GB.
    assert [c[2] for c in fake.calls_named("create", "instance")] == ["1001"]
    assert "offer 1001: 1x H100 SXM, $2.1000/h" in result.output


@pytest.mark.integration
def test_cheapest_moves_on_when_vast_ai_refuses_an_offer(fake: Fake) -> None:
    fake.scenario(search="synthetic_offers_three.json", create_rejects=[1001])
    result = fake.invoke("run-all", *STAGE, "--cheapest", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
    assert [c[2] for c in fake.calls_named("create", "instance")] == ["1001", "1002"]
    assert "vast.ai refused offer 1001" in result.output
    (up, down, cost) = fake.ledger_lines()
    assert cost["kind"] == "cost"
    assert up["offer_id"] == 1002
    assert down["kind"] == "down"


@pytest.mark.integration
def test_cheapest_with_nothing_under_max_dph_rents_nothing(fake: Fake) -> None:
    fake.scenario(search="synthetic_offers_three.json")
    result = fake.invoke("up", *STAGE, "--cheapest", "--max-dph", "2.0", "--yes")
    assert result.exit_code == 1
    assert "no offer fits stage kernels at <= $2.0000/h now" in result.output
    assert fake.calls_named("create") == []


@pytest.mark.integration
def test_offer_and_cheapest_exclude_each_other(fake: Fake) -> None:
    both = fake.invoke("up", *STAGE, "--offer", "1001", "--cheapest", "--max-dph", "2.5", "--yes")
    assert "give exactly one of --offer and --cheapest" in both.output
    neither = fake.invoke("up", *STAGE, "--max-dph", "2.5", "--yes")
    assert "give exactly one of --offer and --cheapest" in neither.output
    assert fake.calls_named("create") == []


@pytest.mark.integration
@pytest.mark.contract
def test_the_fake_search_samples_ids_like_vast_ai(fake: Fake) -> None:
    """Back-to-back identical searches return different subsets, and up still rents."""
    fake.scenario(search="synthetic_offers_three.json", search_sample_seed=7)
    samples = [tuple(o.id for o in vastai.search_offers("num_gpus=1", 10, 80)) for _ in range(6)]
    assert len(set(samples)) > 1
    result = fake.invoke("up", *STAGE, "--offer", "1002", "--max-dph", "2.5", "--yes")
    assert result.exit_code == 0, result.output
