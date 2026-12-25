"""Splits that don't leak, and classification metrics."""

from collections.abc import Iterator, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import rankdata
from sklearn import metrics
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedGroupKFold

from nexus.core.errors import InvalidInputError
from nexus.engines.biomarkers.preprocessing import AnalysisData
from nexus.engines.biomarkers.schemas import (
    CalibrationBin,
    ClassificationMetrics,
    ConfusionMatrix,
    Interval,
    PrecisionRecallPoint,
    RocPoint,
    ScoreMatching,
    SubgroupMetrics,
    ThresholdRow,
)

Indices = npt.NDArray[np.intp]
Floats = npt.NDArray[np.float64]
_MIN_SAMPLES_FOR_CALIBRATION = 20
# A curve is drawn, so it is reduced to this many points. The numbers behind it are the scores,
# which the run keeps; the reduction is for the figure, and the result says what it came from.
_CURVE_POINTS = 200
# The sweep is read by a person choosing a threshold, so it is a short grid rather than every score.
_SWEEP_GRID = tuple(round(0.05 * step, 2) for step in range(1, 20))
# Fewest of a class the engine will report an AUROC, or an AUROC lost, from.
MIN_CLASS_SIZE_FOR_AUROC = 5


class LeakageError(InvalidInputError):
    """Test data would have reached training."""

    code = "data_leakage"


def assert_no_leakage(data: AnalysisData, train: Indices, test: Indices) -> None:
    """No sample, subject or identical profile on both sides."""
    if np.intersect1d(train, test).size:
        raise LeakageError("A sample is in both the training and the test set")
    if set(data.subjects.iloc[train]) & set(data.subjects.iloc[test]):
        raise LeakageError("A subject has samples in both the training and the test set")
    if set(data.profiles.iloc[train]) & set(data.profiles.iloc[test]):
        raise LeakageError(
            "Identical expression profiles appear in both the training and the test set. "
            "Remove the duplicates, or give them the same subject identifier."
        )


def grouped_folds(data: AnalysisData, folds: int, seed: int) -> Iterator[tuple[Indices, Indices]]:
    """Stratified folds that never split a subject. Each one is checked for leakage."""
    for label, name in ((1, "positive"), (0, "negative")):
        subjects = data.subjects[data.labels == label].nunique()
        if subjects < folds:
            raise InvalidInputError(
                f"The {name} class has {subjects} subjects available, "
                f"but {folds}-fold splitting needs at least {folds}"
            )
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(data.log2, data.labels, data.subjects):
        for part in (train, test):
            if data.labels.iloc[part].nunique() < 2:
                raise InvalidInputError(
                    "A split would contain only one class; use fewer folds or more subjects"
                )
        assert_no_leakage(data, train, test)
        yield train, test


def held_out_split(data: AnalysisData, fraction: float, seed: int) -> tuple[Indices, Indices]:
    """Hold out about `fraction` of the subjects."""
    return next(grouped_folds(data, round(1 / fraction), seed))


def fast_auroc(labels: npt.NDArray[np.int64], scores: Floats) -> float:
    """AUROC from Mann-Whitney U. scikit-learn's validation is too slow inside a bootstrap."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    rank_sum = rankdata(scores)[labels == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap_auroc(
    labels: npt.NDArray[np.int64],
    scores: Floats,
    subjects: npt.NDArray[np.object_],
    samples: int,
    seed: int,
) -> Interval | None:
    """95% interval, resampling subjects rather than samples. None if the score is perfect or
    constant.
    """
    generator = np.random.default_rng(seed)
    codes, _ = pd.factorize(subjects)
    members = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    estimates = []
    for _ in range(samples):
        drawn = generator.integers(len(members), size=len(members))
        rows = np.concatenate([members[index] for index in drawn])
        if labels[rows].min() != labels[rows].max():
            estimates.append(fast_auroc(labels[rows], scores[rows]))
    if len(estimates) < samples / 2:
        return None
    low, high = np.quantile(estimates, [0.025, 0.975])
    return Interval(low=low, high=high) if low < high else None


def _reduce(count: int, keep: Sequence[int] = ()) -> Indices:
    """Thin a curve to _CURVE_POINTS, keeping both ends and `keep`."""
    if count <= _CURVE_POINTS:
        return np.arange(count)
    chosen = set(np.linspace(0, count - 1, _CURVE_POINTS).round().astype(int).tolist())
    chosen.update(index for index in keep if 0 <= index < count)
    return np.array(sorted(chosen), dtype=np.intp)


def roc_points(
    truth: npt.NDArray[np.int64], scores: Floats, operating: float | None = None
) -> list[RocPoint]:
    # drop_intermediate would thin the curve by its own rule, which can drop the operating
    # threshold. The reduction below is this module's, so the whole curve is asked for.
    false_positive, true_positive, thresholds = metrics.roc_curve(
        truth, scores, drop_intermediate=False
    )
    # scikit-learn prepends an unreachable threshold so the curve starts at the origin.
    thresholds = np.where(np.isinf(thresholds), np.nextafter(scores.max(), np.inf), thresholds)
    keep = () if operating is None else (int(np.argmin(np.abs(thresholds - operating))),)
    return [
        RocPoint(
            threshold=float(thresholds[index]),
            false_positive_rate=float(false_positive[index]),
            recall=float(true_positive[index]),
        )
        for index in _reduce(len(thresholds), keep)
    ]


def precision_recall_points(
    truth: npt.NDArray[np.int64], scores: Floats, operating: float | None = None
) -> list[PrecisionRecallPoint]:
    """The last point has no threshold."""
    precision, recall, thresholds = metrics.precision_recall_curve(truth, scores)
    keep = () if operating is None else (int(np.argmin(np.abs(thresholds - operating))),)
    return [
        PrecisionRecallPoint(
            threshold=float(thresholds[index]),
            recall=float(recall[index]),
            precision=float(precision[index]),
        )
        for index in _reduce(len(thresholds), keep)
    ]


def threshold_row(truth: npt.NDArray[np.int64], scores: Floats, threshold: float) -> ThresholdRow:
    predicted = scores >= threshold
    positive, negative = truth == 1, truth == 0
    tp = int((predicted & positive).sum())
    fp = int((predicted & negative).sum())
    tn = int((~predicted & negative).sum())
    fn = int((~predicted & positive).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return ThresholdRow(
        threshold=threshold,
        predicted_positive=tp + fp,
        accuracy=(tp + tn) / len(truth),
        balanced_accuracy=(recall + specificity) / 2,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=recall,
        specificity=specificity,
        f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
    )


def threshold_sweep(
    truth: npt.NDArray[np.int64], scores: Floats, operating: float
) -> list[ThresholdRow]:
    grid = sorted({*_SWEEP_GRID, round(operating, 4)})
    return [threshold_row(truth, scores, threshold) for threshold in grid]


def classification_metrics(
    labels: pd.Series,
    scores: Floats,
    subjects: pd.Series,
    bootstrap_samples: int,
    seed: int,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """`labels` must contain both classes. `threshold` only affects the decision metrics, not AUROC,
    AUPRC or Brier.
    """
    truth = labels.to_numpy(dtype=np.int64)
    sweep = threshold_sweep(truth, scores, threshold)
    predicted = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = metrics.confusion_matrix(truth, predicted, labels=[0, 1]).ravel().tolist()
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    calibration = []
    if len(truth) >= _MIN_SAMPLES_FOR_CALIBRATION:
        observed, mean_predicted = calibration_curve(truth, scores, n_bins=5, strategy="quantile")
        calibration = [
            CalibrationBin(mean_predicted=p, observed_fraction=o)
            for p, o in zip(mean_predicted, observed, strict=True)
        ]
    return ClassificationMetrics(
        threshold=threshold,
        sample_count=len(truth),
        accuracy=(tp + tn) / len(truth),
        balanced_accuracy=(recall + specificity) / 2,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=recall,
        specificity=specificity,
        f1=2 * tp / (2 * tp + fp + fn),
        auroc=metrics.roc_auc_score(truth, scores),
        auroc_ci95=bootstrap_auroc(
            truth, scores, subjects.to_numpy(dtype=object), bootstrap_samples, seed
        ),
        auprc=metrics.average_precision_score(truth, scores),
        prevalence=float(truth.mean()),
        brier_score=metrics.brier_score_loss(truth, scores),
        confusion_matrix=ConfusionMatrix(
            true_positive=tp, false_positive=fp, true_negative=tn, false_negative=fn
        ),
        calibration=calibration,
        roc_curve=roc_points(truth, scores, threshold),
        precision_recall_curve=precision_recall_points(truth, scores, threshold),
        threshold_sweep=sweep,
        distinct_thresholds=int(np.unique(scores).size),
        best_threshold_balanced_accuracy=max(
            sweep, key=lambda row: row.balanced_accuracy
        ).threshold,
        best_threshold_f1=max(sweep, key=lambda row: row.f1).threshold,
    )


def subgroup_metrics(
    labels: pd.Series, scores: Floats, metadata: pd.DataFrame, columns: Sequence[str]
) -> list[SubgroupMetrics]:
    truth, predicted = labels.to_numpy(dtype=np.int64), scores >= 0.5
    groups = []
    for column in columns:
        values = metadata[column].to_numpy()
        for value in sorted(set(values)):
            rows = values == value
            positive, negative = rows & (truth == 1), rows & (truth == 0)
            count, positives, negatives = int(rows.sum()), int(positive.sum()), int(negative.sum())
            enough = min(positives, negatives) >= MIN_CLASS_SIZE_FOR_AUROC
            groups.append(
                SubgroupMetrics(
                    column=column,
                    value=str(value),
                    sample_count=count,
                    positive_count=positives,
                    accuracy=float((predicted == truth)[rows].mean()),
                    recall=float(predicted[positive].mean()) if positives else None,
                    specificity=float((~predicted[negative]).mean()) if negatives else None,
                    auroc=fast_auroc(truth[rows], scores[rows]) if enough else None,
                )
            )
    return groups


def match_scores(
    labels: pd.Series, scores: Floats, reference: Sequence[float]
) -> tuple[Floats, ScoreMatching]:
    """Map scores onto the training score distribution by rank. Never looks at the labels.

    Assumes both cohorts have a similar mix. It makes scores comparable, not correct.
    """
    ranks = np.argsort(np.argsort(scores))
    quantiles = (ranks + 0.5) / len(scores)
    mapped = np.interp(
        quantiles, np.arange(len(reference)) / (len(reference) - 1), np.asarray(reference)
    )
    truth = labels.to_numpy(dtype=np.int64)
    calibration = []
    if len(truth) >= _MIN_SAMPLES_FOR_CALIBRATION:
        observed, mean_predicted = calibration_curve(truth, mapped, n_bins=5, strategy="quantile")
        calibration = [
            CalibrationBin(mean_predicted=p, observed_fraction=o)
            for p, o in zip(mean_predicted, observed, strict=True)
        ]
    return mapped, ScoreMatching(
        method=(
            "each score replaced by the training percentile at its own rank in this cohort, taken "
            "from the scores the cross-validation gave samples outside their fitting fold"
        ),
        brier_before=float(metrics.brier_score_loss(truth, scores)),
        brier_after=float(metrics.brier_score_loss(truth, mapped)),
        median_before=float(np.median(scores)),
        median_after=float(np.median(mapped)),
        calibration=calibration,
    )
