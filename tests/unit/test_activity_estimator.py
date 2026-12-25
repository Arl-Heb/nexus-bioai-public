"""The fitted model's threads, which decide whether a run repeats."""

import numpy as np

from nexus.engines.activity.analysis import build_estimator, fit_estimator
from nexus.engines.activity.schemas import ActivityConfig

FEATURES = np.array([[float(row), float(row % 3)] for row in range(24)])
LABELS = np.array([float(row % 5) for row in range(24)])


def config(**changes: object) -> ActivityConfig:
    return ActivityConfig(activity_column="activity", **changes)


def test_a_fitted_forest_predicts_on_one_thread() -> None:
    """Threads add the trees' answers in whatever order they finish, so two runs of the same
    analysis came back with different last digits.
    """
    fitted = fit_estimator(build_estimator(config(trees=10), n_jobs=-1), FEATURES, LABELS)
    assert fitted[-1].n_jobs == 1
    assert len(fitted[-1].estimators_) == 10


def test_a_model_with_no_threads_to_take_away_is_left_alone() -> None:
    fitted = fit_estimator(build_estimator(config(estimator="linear"), n_jobs=-1), FEATURES, LABELS)
    assert not hasattr(fitted[-1], "n_jobs")
    assert fitted.predict(FEATURES).shape == (24,)
