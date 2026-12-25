"""A result has to survive being stored and read back, or the run is lost."""

import pytest
from pydantic import BaseModel

from nexus.core.errors import NexusError
from nexus.experiments.worker import stored_form


class _Result(BaseModel):
    score: float
    spread: float | None = None


def test_a_result_that_reads_back_is_returned_as_it_will_be_stored() -> None:
    assert stored_form(_Result(score=0.5, spread=None), "demo") == {"score": 0.5, "spread": None}


def test_a_nan_in_a_field_that_cannot_hold_one_is_refused() -> None:
    """Pydantic writes a nan as null, and null does not read back into a float."""
    with pytest.raises(NexusError, match="does not survive being stored"):
        stored_form(_Result(score=float("nan")), "demo")


def test_a_nan_where_the_field_allows_nothing_is_stored_as_nothing() -> None:
    """Which is why a field that can be missing is the fix, not a nan the schema tolerates."""
    assert stored_form(_Result(score=0.5, spread=float("nan")), "demo")["spread"] is None


def test_a_hazard_effect_with_no_standard_error_reads_back() -> None:
    """The case that used to store nan: no error means no statistic and no interval."""
    from nexus.engines.survival.schemas import HazardEffect

    effect = HazardEffect(name="x", hazard_ratio=1.0, lower=None, upper=None)
    assert stored_form(effect, "survival") == {
        "name": "x",
        "hazard_ratio": 1.0,
        "lower": None,
        "upper": None,
        "statistic": None,
        "p_value": None,
        "q_value": None,
        "direction": "",
        "separated": False,
        "assumption_p_value": None,
    }


def test_a_result_of_the_wrong_schema_for_its_kind_is_refused() -> None:
    """An engine returning a different model than it declares would send a reader to the wrong
    schema, and the run would look fine until someone opened it.
    """

    class Impostor(BaseModel):
        sample_count: int = 4

    with pytest.raises(NexusError, match="where it declares"):
        stored_form(Impostor(), "biomarker_discovery")
