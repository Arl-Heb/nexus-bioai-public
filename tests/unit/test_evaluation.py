"""Scoring predicted probabilities at a chosen decision threshold."""

import numpy as np
import pandas as pd
import pytest

from nexus.engines.biomarkers.evaluation import classification_metrics, match_scores


def test_a_threshold_moves_the_decisions_and_not_the_ranking() -> None:
    """A cohort whose scores all sit low is ranked correctly and decided wrongly at 0.5."""
    labels = pd.Series([0, 0, 0, 1, 1, 1])
    subjects = pd.Series([f"s{index}" for index in range(6)])
    scores = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    at_half = classification_metrics(labels, scores, subjects, 100, 0, 0.5)
    at_own = classification_metrics(labels, scores, subjects, 100, 0, 0.035)
    assert at_half.auroc == at_own.auroc == 1.0
    assert at_half.threshold == 0.5
    assert at_own.threshold == 0.035
    assert at_half.recall == 0.0
    assert at_own.recall == 1.0
    assert at_own.specificity == 1.0


def reference() -> list[float]:
    """A model whose training scores ran the whole range, as percentiles."""
    return [index / 100 for index in range(101)]


def test_mapping_scores_keeps_their_order() -> None:
    labels = pd.Series([0, 0, 1, 1])
    scores = np.array([0.001, 0.004, 0.002, 0.003])
    mapped, _ = match_scores(labels, scores, reference())
    assert list(np.argsort(mapped)) == list(np.argsort(scores))


def test_mapping_puts_a_shifted_cohort_back_on_the_training_scale() -> None:
    """Scores crushed against zero come back spread over the range the model trained on."""
    labels = pd.Series([0] * 10 + [1] * 10)
    scores = np.linspace(1e-6, 2e-6, 20)
    mapped, matching = match_scores(labels, scores, reference())
    assert matching.median_before < 0.001
    assert matching.median_after == pytest.approx(0.5, abs=0.05)
    assert mapped.min() >= 0.0
    assert mapped.max() <= 1.0
    assert matching.brier_after < matching.brier_before


def test_mapping_does_not_improve_a_cohort_the_model_cannot_rank() -> None:
    labels = pd.Series([0, 1] * 10)
    scores = np.linspace(1e-6, 2e-6, 20)
    matching = match_scores(labels, scores, reference())[1]
    assert matching.brier_after > 0.2


def test_the_mapping_states_what_it_did() -> None:
    labels = pd.Series([0, 0, 1, 1])
    matching = match_scores(labels, np.array([0.1, 0.2, 0.3, 0.4]), reference())[1]
    assert "rank" in matching.method
    assert "outside their fitting fold" in matching.method


def cohort(count: int, seed: int = 1) -> tuple[pd.Series, np.ndarray, pd.Series]:
    """A cohort whose scores carry real signal, for curves to be measured over."""
    generator = np.random.default_rng(seed)
    truth = generator.integers(0, 2, count)
    scores = np.clip(0.5 + 0.25 * truth + generator.normal(0, 0.2, count), 0.001, 0.999)
    subjects = pd.Series([f"s{index}" for index in range(count)])
    return pd.Series(truth), scores, subjects


@pytest.mark.parametrize("count", [40, 300, 5000])
def test_the_curve_integrates_to_the_auroc_it_is_drawn_beside(count: int) -> None:
    """The reduction is for drawing, so it must not change the area the curve encloses."""
    labels, scores, subjects = cohort(count)
    measured = classification_metrics(labels, scores, subjects, 20, 0)
    curve = measured.roc_curve
    area = float(
        np.trapezoid(
            [point.recall for point in curve], [point.false_positive_rate for point in curve]
        )
    )
    assert area == pytest.approx(measured.auroc, abs=5e-4)
    assert len(curve) <= 201
    assert measured.distinct_thresholds >= len(curve) - 1
    assert [point.false_positive_rate for point in curve] == sorted(
        point.false_positive_rate for point in curve
    )


def test_the_curves_keep_the_point_at_the_threshold_in_use() -> None:
    """A figure has to be able to mark where the model is actually operating."""
    labels, scores, subjects = cohort(5000)
    measured = classification_metrics(labels, scores, subjects, 20, 0, 0.6)
    assert any(abs(point.threshold - 0.6) < 0.001 for point in measured.roc_curve)
    assert any(abs(point.threshold - 0.6) < 0.001 for point in measured.precision_recall_curve)
    operating = next(point for point in measured.roc_curve if abs(point.threshold - 0.6) < 0.001)
    assert operating.recall == pytest.approx(measured.recall)
    assert operating.false_positive_rate == pytest.approx(1 - measured.specificity)


def test_the_sweep_agrees_with_the_metrics_at_the_threshold_in_use() -> None:
    """The sweep is the same arithmetic, so one row of it must be the headline numbers."""
    labels, scores, subjects = cohort(300)
    measured = classification_metrics(labels, scores, subjects, 20, 0, 0.45)
    row = next(row for row in measured.threshold_sweep if row.threshold == 0.45)
    assert (row.accuracy, row.recall, row.specificity, row.f1) == pytest.approx(
        (measured.accuracy, measured.recall, measured.specificity, measured.f1)
    )
    assert row.precision == pytest.approx(measured.precision)
    assert row.predicted_positive == (
        measured.confusion_matrix.true_positive + measured.confusion_matrix.false_positive
    )


def test_the_sweep_covers_the_grid_and_names_the_best_rows() -> None:
    labels, scores, subjects = cohort(300)
    measured = classification_metrics(labels, scores, subjects, 20, 0)
    thresholds = [row.threshold for row in measured.threshold_sweep]
    assert thresholds == sorted(thresholds)
    assert 0.05 in thresholds
    assert 0.95 in thresholds
    best = max(measured.threshold_sweep, key=lambda row: row.balanced_accuracy)
    assert measured.best_threshold_balanced_accuracy == best.threshold
    assert (
        measured.best_threshold_f1
        == max(measured.threshold_sweep, key=lambda row: row.f1).threshold
    )
    # The lowest threshold calls nearly everything positive: every positive is caught, and
    # almost nothing is told apart (a few scores fall below 0.05, so specificity is not exactly 0).
    lowest = measured.threshold_sweep[0]
    assert lowest.recall == 1.0
    assert lowest.specificity < 0.05
    assert lowest.predicted_positive > 0.95 * measured.sample_count


def test_a_cohort_the_model_cannot_rank_has_a_diagonal_curve() -> None:
    """Scores with no signal give a curve along the diagonal, which is what a reader must see."""
    labels = pd.Series([0, 1] * 50)
    scores = np.linspace(0.1, 0.9, 100)
    subjects = pd.Series([f"s{index}" for index in range(100)])
    measured = classification_metrics(labels, scores, subjects, 20, 0)
    assert measured.auroc == pytest.approx(0.5, abs=0.02)
    off_diagonal = [abs(point.recall - point.false_positive_rate) for point in measured.roc_curve]
    assert max(off_diagonal) < 0.05
