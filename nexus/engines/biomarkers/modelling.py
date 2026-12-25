import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nexus.engines.biomarkers.batch import BatchCorrection, fit_batch_correction
from nexus.engines.biomarkers.evaluation import (
    MIN_CLASS_SIZE_FOR_AUROC,
    Floats,
    Indices,
    classification_metrics,
    fast_auroc,
    grouped_folds,
    subgroup_metrics,
)
from nexus.engines.biomarkers.preprocessing import (
    COVARIATE_PREFIX,
    AnalysisData,
    covariate_columns,
    model_inputs,
    subset,
)
from nexus.engines.biomarkers.schemas import (
    BiomarkerConfig,
    CrossValidationResult,
    FeatureImportance,
    ModelName,
    ModelResult,
    TuningResult,
)


def _expression_steps(config: BiomarkerConfig) -> Pipeline:
    return Pipeline(
        [
            # A feature that is empty in one fold becomes constant and is dropped next.
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("drop_constant", VarianceThreshold()),
            ("select", SelectKBest(f_classif, k=config.selected_features)),
            ("scale", StandardScaler()),
        ]
    )


def build_pipeline(name: ModelName, config: BiomarkerConfig, n_jobs: int) -> Pipeline:
    """Everything that learns goes in the pipeline, so each fold refits all of it. Covariates skip
    feature selection.
    """
    classifiers = {
        "logistic_regression": LogisticRegression(alpha=config.logistic_alpha, max_iter=5000),
        "random_forest": RandomForestClassifier(
            n_estimators=config.forest_trees, random_state=config.seed, n_jobs=n_jobs
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=config.boosting_rounds, random_state=config.seed
        ),
    }
    categorical, numeric = covariate_columns(config)
    if not categorical and not numeric:
        return Pipeline([*_expression_steps(config).steps, ("classify", classifiers[name])])
    prepare = ColumnTransformer(
        [
            (
                "categorical",
                # A level absent from the training fold becomes all zeros, never an error.
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                [f"{COVARIATE_PREFIX}{column}" for column in categorical],
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                [f"{COVARIATE_PREFIX}{column}" for column in numeric],
            ),
        ],
        # Everything else is expression: selection and scaling are fitted on those columns.
        remainder=_expression_steps(config),
        verbose_feature_names_out=False,
    )
    return Pipeline([("prepare", prepare), ("classify", classifiers[name])])


# Small grids: enough to matter, few enough to stay honest about how little data there is.
_GRIDS: dict[ModelName, dict[str, list[Any]]] = {
    "logistic_regression": {"classify__alpha": [0.1, 1.0, 10.0]},
    "random_forest": {
        "classify__max_features": ["sqrt", 0.1],
        "classify__min_samples_leaf": [1, 5],
    },
    "gradient_boosting": {"classify__learning_rate": [0.05, 0.1], "classify__max_depth": [2, 3]},
}


def candidates(name: ModelName) -> int:
    return int(np.prod([len(values) for values in _GRIDS[name].values()]))


def tune(
    name: ModelName,
    data: AnalysisData,
    config: BiomarkerConfig,
    n_jobs: int,
    covariates: tuple[Sequence[str], Sequence[str]] = ((), ()),
) -> dict[str, int | float | str]:
    """Inner cross-validation. Called per outer fold, so it never sees the data it's scored on."""
    splits = list(grouped_folds(data, config.inner_folds, config.seed))
    search = GridSearchCV(
        build_pipeline(name, config, n_jobs),
        _GRIDS[name],
        scoring="roc_auc",
        cv=splits,
        refit=False,
        error_score="raise",
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"k=\d+ is greater than n_features")
        search.fit(model_inputs(data, *covariates), data.labels)
    return {name.removeprefix("classify__"): value for name, value in search.best_params_.items()}


def _hyperparameters(name: ModelName, config: BiomarkerConfig) -> dict[str, Any]:
    specific: dict[ModelName, dict[str, Any]] = {
        "logistic_regression": {"alpha": config.logistic_alpha, "penalty": "l2"},
        "random_forest": {"n_estimators": config.forest_trees},
        "gradient_boosting": {"n_estimators": config.boosting_rounds},
    }
    return {"selected_features": config.selected_features, "seed": config.seed, **specific[name]}


def _fit(
    name: ModelName,
    config: BiomarkerConfig,
    n_jobs: int,
    values: pd.DataFrame,
    labels: pd.Series,
    chosen: Mapping[str, int | float | str] | None = None,
) -> Pipeline:
    pipeline = build_pipeline(name, config, n_jobs)
    if chosen:
        pipeline.set_params(**{f"classify__{key}": value for key, value in chosen.items()})
    with warnings.catch_warnings():
        # Keeping all features when fewer than k are available is the intended behaviour.
        warnings.filterwarnings("ignore", message=r"k=\d+ is greater than n_features")
        pipeline.fit(values, labels)
    if name == "random_forest":
        # Starting threads costs more than predicting a few hundred samples.
        pipeline[-1].set_params(n_jobs=1)
    return pipeline


def positive_probability(pipeline: Pipeline, values: pd.DataFrame) -> Floats:
    return np.asarray(pipeline.predict_proba(values)[:, 1], dtype=np.float64)


def selected_names(pipeline: Pipeline) -> list[str]:
    return [str(name) for name in pipeline[:-1].get_feature_names_out()]


@dataclass(frozen=True)
class FittedModel:
    pipeline: Pipeline
    result: ModelResult
    # Every score the cross-validation produced for a sample while it was out of the fitting fold.
    # Honest as a reference distribution precisely because no fold scored its own training samples.
    out_of_fold_scores: tuple[float, ...] = ()


def train_and_evaluate(
    name: ModelName,
    data: AnalysisData,
    train: Indices,
    test: Indices,
    folds: list[tuple[Indices, Indices]],
    config: BiomarkerConfig,
    n_jobs: int,
) -> FittedModel:
    """Cross-validate, refit on all the training data, score the test set once.

    `folds` index into the training set, not the whole cohort.
    """
    training = subset(data, train)
    covariates = (
        (config.categorical_covariates, config.numeric_covariates)
        if config.model_covariates
        else ((), ())
    )
    train_labels = training.labels
    uncorrected = 0

    def values(rows: AnalysisData, correction: BatchCorrection | None) -> pd.DataFrame:
        nonlocal uncorrected
        if correction is None or rows.batches is None:
            return model_inputs(rows, *covariates)
        corrected, untouched = correction.apply(rows.log2, rows.batches)
        uncorrected += untouched
        return model_inputs(replace(rows, log2=corrected), *covariates)

    aurocs, auprcs = [], []
    out_of_fold: list[float] = []
    selections: dict[str, int] = {}
    by_fold: list[dict[str, int | float | str]] = []
    for fit_rows, score_rows in folds:
        fitting = subset(training, fit_rows)
        # Estimated on this fold's fitting rows alone, so no scored sample helped to correct
        # itself, and with the class in the model, so the difference between classes stays.
        correction = (
            fit_batch_correction(fitting.log2, fitting.batches, fitting.labels)
            if config.remove_batch_effect and fitting.batches is not None
            else None
        )
        fit_values = values(fitting, correction)
        score_values = values(subset(training, score_rows), correction)
        chosen = tune(name, fitting, config, n_jobs, covariates) if config.tune else None
        if chosen:
            by_fold.append(chosen)
        fold = _fit(
            name,
            config,
            n_jobs,
            fit_values,
            train_labels.iloc[fit_rows],
            chosen,
        )
        scores = positive_probability(fold, score_values)
        out_of_fold.extend(float(score) for score in scores)
        aurocs.append(float(roc_auc_score(train_labels.iloc[score_rows], scores)))
        auprcs.append(float(average_precision_score(train_labels.iloc[score_rows], scores)))
        for feature in selected_names(fold):
            selections[feature] = selections.get(feature, 0) + 1

    final = tune(name, training, config, n_jobs, covariates) if config.tune else None
    whole = (
        fit_batch_correction(training.log2, training.batches, training.labels)
        if config.remove_batch_effect and training.batches is not None
        else None
    )
    pipeline = _fit(name, config, n_jobs, values(training, whole), train_labels, final)
    test_values = values(subset(data, test), whole)
    test_labels = data.labels.iloc[test]
    test_scores = positive_probability(pipeline, test_values)
    result = ModelResult(
        name=name,
        hyperparameters=_hyperparameters(name, config) | dict(final or {}),
        cross_validation=CrossValidationResult(
            folds=len(folds),
            auroc_mean=float(np.mean(aurocs)),
            auroc_sd=float(np.std(aurocs, ddof=1)),
            auprc_mean=float(np.mean(auprcs)),
            auroc_by_fold=aurocs,
        ),
        tuning=TuningResult(
            inner_folds=config.inner_folds,
            candidates=candidates(name),
            chosen=final,
            chosen_by_fold=by_fold,
        )
        if final
        else None,
        held_out=classification_metrics(
            test_labels,
            test_scores,
            data.subjects.iloc[test],
            config.bootstrap_samples,
            config.seed,
        ),
        subgroups=subgroup_metrics(
            test_labels, test_scores, data.metadata.iloc[test], config.subgroup_columns
        ),
        features=_explain(pipeline, test_values, test_labels, selections, len(folds), config),
        samples_in_unseen_batches=uncorrected,
    )
    return FittedModel(pipeline, result, tuple(sorted(out_of_fold)))


def _permutation_importance(
    classifier: Any,  # noqa: ANN401
    values: Floats,
    labels: npt.NDArray[np.int64],
    repeats: int,
    seed: int,
) -> tuple[Floats, Floats]:
    """Mean and SD of the AUROC lost per column. Predicts all repeats in one call, which is much
    faster for forests.
    """
    generator = np.random.default_rng(seed)
    reference = fast_auroc(labels, classifier.predict_proba(values)[:, 1])
    drops = np.empty((values.shape[1], repeats))
    for column in range(values.shape[1]):
        shuffled = np.tile(values, (repeats, 1))
        copies = np.tile(values[:, column], (repeats, 1))
        shuffled[:, column] = generator.permuted(copies, axis=1).ravel()
        scores = classifier.predict_proba(shuffled)[:, 1].reshape(repeats, -1)
        drops[column] = [reference - fast_auroc(labels, row) for row in scores]
    return drops.mean(axis=1), drops.std(axis=1)


def _explain(
    pipeline: Pipeline,
    test_values: pd.DataFrame,
    test_labels: pd.Series,
    selections: dict[str, int],
    folds: int,
    config: BiomarkerConfig,
) -> list[FeatureImportance]:
    """Which features the model uses. Not evidence of cause."""
    classifier = pipeline[-1]
    labels = test_labels.to_numpy(dtype=np.int64)
    positives = int(labels.sum())
    # The importance is an AUROC lost, and the engine already refuses to report an AUROC from
    # fewer than five of a class. A drop measured on two held-out samples is one of three numbers.
    measurable = min(positives, len(labels) - positives) >= MIN_CLASS_SIZE_FOR_AUROC
    # Permuting only the selected features is enough: the model ignores all others.
    means, deviations = (
        _permutation_importance(
            classifier,
            np.asarray(pipeline[:-1].transform(test_values)),
            labels,
            config.permutation_repeats,
            config.seed,
        )
        if measurable
        else (None, None)
    )
    native = (
        classifier.coef_[0] if hasattr(classifier, "coef_") else classifier.feature_importances_
    )
    features = [
        FeatureImportance(
            feature_id=feature,
            native_importance=float(native[i]),
            permutation_importance=None if means is None else float(means[i]),
            permutation_sd=None if deviations is None else float(deviations[i]),
            selection_frequency=selections.get(feature, 0) / folds,
        )
        for i, feature in enumerate(selected_names(pipeline))
    ]
    return sorted(
        features,
        key=lambda item: (-(item.permutation_importance or 0.0), -abs(item.native_importance)),
    )
