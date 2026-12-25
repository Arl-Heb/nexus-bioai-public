"""Every refusal a config promises, exercised once.

A refusal nobody runs is a refusal that can be broken by an edit and stay broken: the configs that
should have been turned away are simply accepted, and the engine behind them does something nobody
asked for. These were found by reading the branches the suite never reached.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from nexus.datasets.manifest import Imaging, Projection, StackAxis
from nexus.engines.activity.schemas import ActivityConfig
from nexus.engines.biomarkers.schemas import BiomarkerConfig
from nexus.engines.imaging.schemas import ImagingConfig
from nexus.engines.microbiome.schemas import MicrobiomeConfig
from nexus.engines.survival.schemas import SurvivalConfig

ACTIVITY: dict[str, Any] = {"activity_column": "activity"}
BIOMARKERS: dict[str, Any] = {
    "label_column": "condition",
    "positive_class": "case",
    "negative_class": "control",
}
MICROBIOME: dict[str, Any] = {
    "group_column": "condition",
    "first_group": "case",
    "second_group": "control",
}
SURVIVAL: dict[str, Any] = {"time_column": "time_to_event", "event_column": "event"}


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"use_fingerprints": False, "use_descriptors": False}, "fingerprints, descriptors"),
    ],
)
def test_the_activity_config_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        ActivityConfig(**(ACTIVITY | changes))


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"models": ["logistic_regression", "logistic_regression"]}, "models must not repeat"),
        ({"categorical_covariates": ["batch", "batch"]}, "covariates must not repeat"),
        ({"numeric_covariates": ["age", "age"]}, "covariates must not repeat"),
    ],
)
def test_the_biomarker_config_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        BiomarkerConfig(**(BIOMARKERS | changes))


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"group_column": "condition"}, "give group_column, first_group and second_group"),
        ({"group_column": "condition", "first_group": "a", "second_group": "a"}, "must differ"),
        ({"bleed_matrix": [[1.0]]}, "two channels or more"),
    ],
)
def test_the_imaging_config_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        ImagingConfig(**changes)


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        (
            {"condition_order": ["case", "control"]},
            "paired design over three or more conditions",
        ),
        (
            {
                "categorical_covariates": ["batch"],
                "numeric_covariates": ["batch"],
            },
            "either categorical or numeric",
        ),
        (
            {"categorical_covariates": ["condition"]},
            "group column cannot also be a covariate",
        ),
        (
            {
                "design": "paired",
                "subject_column": "subject",
                "additional_groups": ["third"],
                "condition_order": ["case", "control", "fourth"],
            },
            "name every group of the run exactly once",
        ),
        (
            {"taxon_test": "bias_corrected", "design": "paired", "subject_column": "subject"},
            "use the centred log-ratio test for a paired design",
        ),
        ({"factor_columns": ["batch", "batch"]}, "named only once"),
        (
            {"factor_columns": ["batch", "site"], "cross_factors": ["batch*site", "site*batch"]},
            "crossed only once",
        ),
        ({"gradient_columns": ["age", "age"]}, "gradient column may be named only once"),
    ],
)
def test_the_microbiome_config_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        MicrobiomeConfig(**(MICROBIOME | changes))


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        (
            {
                "group_column": "condition",
                "event_value": "1",
                "competing_values": ["2", "2"],
                "subdistribution": True,
                "numeric_covariates": ["age"],
            },
            "competing value is named twice",
        ),
        (
            {"group_column": "condition", "period_breaks": [4.0, 4.0]},
            "break is named twice",
        ),
        ({"groups": ["case", "control"]}, "needs the column they are values of"),
        (
            {"group_column": "condition", "groups": ["case", "case"]},
            "group is named twice",
        ),
        (
            {
                "time_varying_covariates": ["exposed", "exposed"],
                "measurement_time_column": "measured_at",
                "subject_column": "subject",
            },
            "time-varying covariate is named twice",
        ),
    ],
)
def test_the_survival_config_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        SurvivalConfig(**(SURVIVAL | changes))


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        (
            {"projection": Projection.PLANE},
            "'plane_index' is needed exactly when the projection is 'plane'",
        ),
        (
            {"planes_are": StackAxis.DEPTH, "moments_per_channel": 4, "time_index": 0},
            "set 'planes_are' to channel",
        ),
        (
            {
                "planes_are": StackAxis.CHANNEL,
                "moments_per_channel": 4,
                "time_index": 0,
                "projection": Projection.MAXIMUM,
            },
            # The general rule gets there first, which is why the lapse block no longer
            # carries a refusal of its own.
            "planes that are channels are not flattened by a projection",
        ),
    ],
)
def test_the_imaging_manifest_block_refuses(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValidationError, match=says):
        Imaging(**changes)
