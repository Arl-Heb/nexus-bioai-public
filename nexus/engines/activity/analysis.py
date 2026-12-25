"""Fit and score activity models.

Folds never split a scaffold, and every evaluation is repeated with shuffled labels to see what
chance scores.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound
from nexus.engines.activity.domain import nearest_similarity
from nexus.engines.activity.schemas import (
    PREDICTION_ROWS,
    ActivityConfig,
    FoldScore,
    PredictionPoint,
)

Matrix = NDArray[np.float64]
Vector = NDArray[np.float64]
Groups = NDArray[np.str_]
# Below this, a score over part of the held-out compounds says more about the split than the model.
_MIN_FOR_A_PART = 5


@dataclass(frozen=True)
class Evaluation:
    folds: list[FoldScore]
    predictions: Vector
    truth: Vector
    nearest_similarity: Vector


def build_estimator(config: ActivityConfig, *, n_jobs: int) -> Pipeline:
    if config.task == "classification":
        model: Any = (
            RandomForestClassifier(
                n_estimators=config.trees, random_state=config.seed, n_jobs=n_jobs
            )
            if config.estimator == "random_forest"
            else LogisticRegression(max_iter=1000, random_state=config.seed)
        )
    else:
        model = (
            RandomForestRegressor(
                n_estimators=config.trees, random_state=config.seed, n_jobs=n_jobs
            )
            if config.estimator == "random_forest"
            else Ridge(random_state=config.seed)
        )
    # A forest does not need scaling; a linear model does, and a constant column must not divide.
    return Pipeline([("scale", StandardScaler(with_mean=False)), ("model", model)])


def fit_estimator(estimator: Pipeline, features: Matrix, labels: Vector) -> Pipeline:
    """Fit, then take the forest off its threads. Threads add the trees' answers in whatever order
    they finish, which moves the last digits of every score, so the same run twice gave slightly
    different numbers. Predicting a held-out fold is a few hundred rows and does not need them.
    """
    estimator.fit(features, labels)
    model = estimator[-1]
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)
    return estimator


def folds_by_scaffold(
    config: ActivityConfig, features: Matrix, labels: Vector, groups: Groups
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Folds that never split a scaffold. Stratified for classification."""
    distinct = len(set(groups.tolist()))
    if distinct < config.cv_folds:
        raise InvalidInputError(
            f"The set has {distinct} distinct scaffolds, and {config.cv_folds}-fold splitting by "
            f"scaffold needs at least {config.cv_folds}. Use fewer folds or a more varied set."
        )
    if config.task == "classification":
        splitter = StratifiedGroupKFold(config.cv_folds, shuffle=True, random_state=config.seed)
        yield from splitter.split(features, labels.astype(int), groups)
        return
    yield from GroupKFold(config.cv_folds).split(features, labels, groups)


def evaluate(
    config: ActivityConfig,
    features: Matrix,
    labels: Vector,
    groups: Groups,
    *,
    n_jobs: int,
    prints: Sequence[Any] | None = None,
) -> Evaluation:
    """Fit on each training fold, score on the rest. `prints` adds each compound's similarity to its
    training fold.
    """
    predictions = np.full(len(labels), np.nan, dtype=np.float64)
    similarity = np.full(len(labels), np.nan, dtype=np.float64)
    scores: list[FoldScore] = []
    for number, (train, test) in enumerate(
        folds_by_scaffold(config, features, labels, groups), start=1
    ):
        if config.task == "classification" and len(set(labels[train].tolist())) < 2:
            raise InvalidInputError(
                "A training fold holds only one class. Move the activity threshold, or use a set "
                "with actives and inactives spread over more scaffolds."
            )
        estimator = fit_estimator(
            build_estimator(config, n_jobs=n_jobs), features[train], labels[train]
        )
        predicted = predict(estimator, features[test], config)
        predictions[test] = predicted
        if prints is not None:
            similarity[test] = nearest_similarity(
                [prints[index] for index in test], [prints[index] for index in train]
            )
        scores.append(
            FoldScore(
                fold=number,
                train_compounds=len(train),
                test_compounds=len(test),
                test_scaffolds=len(set(groups[test].tolist())),
                score=score_predictions(labels[test], predicted, config),
                error=(
                    None
                    if config.task == "classification"
                    else float(np.sqrt(mean_squared_error(labels[test], predicted)))
                ),
            )
        )
    return Evaluation(
        folds=scores, predictions=predictions, truth=labels, nearest_similarity=similarity
    )


def predict(estimator: Pipeline, features: Matrix, config: ActivityConfig) -> Vector:
    if config.task == "classification":
        return np.asarray(estimator.predict_proba(features)[:, 1], dtype=np.float64)
    return np.asarray(estimator.predict(features), dtype=np.float64)


def score_predictions(truth: Vector, predicted: Vector, config: ActivityConfig) -> float | None:
    """None where an AUROC cannot be taken, which is when the held-out truth is all one class."""
    if config.task == "classification":
        if len(set(truth.tolist())) < 2:
            return None
        return float(roc_auc_score(truth, predicted))
    return float(r2_score(truth, predicted))


def baseline_score(config: ActivityConfig, labels: Vector, groups: Groups) -> float:
    """Score of a model with no features. Done per fold, since the training mean can do worse than
    zero.
    """
    if config.task == "classification":
        return 0.5
    truth, predicted = [], []
    for train, test in folds_by_scaffold(config, np.zeros((len(labels), 1)), labels, groups):
        truth.extend(labels[test].tolist())
        predicted.extend([float(labels[train].mean())] * len(test))
    return float(r2_score(truth, predicted))


def shuffled_scores(
    config: ActivityConfig, features: Matrix, labels: Vector, groups: Groups, *, n_jobs: int
) -> list[float]:
    """The same evaluation with shuffled labels."""
    generator = np.random.default_rng(config.seed)
    results = []
    for _ in range(config.shuffled_repeats):
        shuffled = labels.copy()
        generator.shuffle(shuffled)
        if config.task == "classification" and len(set(shuffled.tolist())) < 2:
            continue
        outcome = evaluate(config, features, shuffled, groups, n_jobs=n_jobs)
        # Same as the run itself: a fold holding out one class gives no AUROC, and averaging it in
        # would make the whole control nan, which nothing can then be compared against.
        scored = [fold.score for fold in outcome.folds if fold.score is not None]
        if scored:
            results.append(float(np.mean(scored)))
    return results


def pooled_metrics(evaluation: Evaluation, config: ActivityConfig) -> dict[str, float]:
    """Metrics over all held-out predictions together."""
    truth, predicted = evaluation.truth, evaluation.predictions
    if config.task == "classification":
        return {
            "auroc": float(roc_auc_score(truth, predicted)),
            "accuracy": float(accuracy_score(truth, (predicted >= 0.5).astype(int))),
            "active_fraction": float(truth.mean()),
        }
    return {
        "r2": float(r2_score(truth, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
        "mae": float(mean_absolute_error(truth, predicted)),
        "pearson_r": float(np.corrcoef(truth, predicted)[0, 1]),
    }


def feature_importance(
    estimator: Pipeline,
    features: Matrix,
    labels: Vector,
    names: Sequence[str],
    *,
    top: int,
    seed: int,
    n_jobs: int,
) -> list[tuple[str, float]]:
    """Permutation importance. The forest's own favours features with many distinct values."""
    outcome = permutation_importance(
        estimator, features, labels, n_repeats=5, random_state=seed, n_jobs=n_jobs
    )
    order = np.argsort(outcome.importances_mean)[::-1][:top]
    return [(names[index], float(outcome.importances_mean[index])) for index in order]


def domain_scores(
    evaluation: Evaluation, config: ActivityConfig
) -> tuple[float | None, float | None]:
    """The metric inside the domain, and outside it."""
    inside = evaluation.nearest_similarity >= config.inside_domain_above
    parts = []
    for rows in (inside, ~inside):
        truth, predicted = evaluation.truth[rows], evaluation.predictions[rows]
        # A score needs enough compounds to mean anything, and for classification both classes.
        usable = len(truth) >= _MIN_FOR_A_PART and (
            config.task == "regression" or len(set(truth.tolist())) == 2
        )
        parts.append(score_predictions(truth, predicted, config) if usable else None)
    return parts[0], parts[1]


def prediction_rows(
    compounds: Sequence[Compound],
    measured: Vector,
    predicted: Vector,
    similarity: Vector,
    threshold: float,
) -> list[PredictionPoint]:
    """Every nth prediction above the cap. Not the first n, because files are often sorted by
    activity.
    """
    rows = [
        PredictionPoint(
            compound_id=compound.identifier,
            measured=float(truth),
            predicted=float(guess),
            # A model that carries no training structures leaves the distance unknown, and an
            # unknown distance is not the same as a distant one.
            nearest_similarity=float(distance) if np.isfinite(distance) else None,
            inside_domain=bool(distance >= threshold) if np.isfinite(distance) else None,
        )
        for compound, truth, guess, distance in zip(
            compounds, measured, predicted, similarity, strict=True
        )
        if np.isfinite(guess)
    ]
    if len(rows) <= PREDICTION_ROWS:
        return rows
    step = len(rows) / PREDICTION_ROWS
    return [rows[int(index * step)] for index in range(PREDICTION_ROWS)]
