"""The biomarker discovery run."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.expression import load_expression
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput, TrainedModel
from nexus.engines.biomarkers.evaluation import (
    classification_metrics,
    grouped_folds,
    held_out_split,
)
from nexus.engines.biomarkers.modelling import FittedModel, selected_names, train_and_evaluate
from nexus.engines.biomarkers.preprocessing import (
    COVARIATE_PREFIX,
    covariate_columns,
    in_feature_space,
    model_inputs,
    prepare,
    require_columns,
    subject_digests,
    subset,
)
from nexus.engines.biomarkers.quality import assess_quality
from nexus.engines.biomarkers.report import render_model_card, render_training_report
from nexus.engines.biomarkers.schemas import (
    BiomarkerConfig,
    BiomarkerResult,
    Candidate,
    DifferentialResult,
    ExternalValidationResult,
    ModelResult,
    SplitSummary,
)
from nexus.engines.biomarkers.statistics import (
    differential_analysis,
    expression_block,
    principal_components,
    strongest_correlations,
)

LIMITATIONS = [
    "Exploratory research output. It is not clinically validated and must not guide "
    "diagnosis or treatment.",
    "Candidates are statistical associations in one cohort, not evidence of causation "
    "or mechanism.",
    "Covariate adjustment, where configured, applies to the differential analysis only. The models "
    "are not adjusted and can learn batch effects.",
    "Differential statistics use the whole cohort, including the held-out samples, so they are "
    "not independent confirmation of the model results.",
    "Performance on another cohort can be lower; run an external validation.",
]
_UNTUNED = "Hyperparameters are fixed by the configuration and were not tuned."
_TUNED = (
    "Hyperparameters were chosen inside each training fold, so the reported performance is not "
    "optimistic about that choice, but the inner loop sees few subjects and its choice can be "
    "unstable. The chosen values of each fold are in the results."
)
_NEAR_PERFECT_AUROC = 0.995


def _candidates(differential: DifferentialResult, primary: ModelResult) -> list[Candidate]:
    """The features the primary model uses. Covariates are left out."""
    statistics = {row.feature_id: row for row in differential.features}
    return [
        Candidate(
            feature_id=feature.feature_id,
            log2_fold_change=statistics[feature.feature_id].log2_fold_change,
            hedges_g=statistics[feature.feature_id].hedges_g,
            q_value=statistics[feature.feature_id].q_value,
            selection_frequency=feature.selection_frequency,
            permutation_importance=feature.permutation_importance,
        )
        for feature in primary.features
        if feature.feature_id in statistics
    ]


def _performance_warnings(primary: ModelResult) -> list[str]:
    warnings = []
    interval = primary.held_out.auroc_ci95
    if interval is None:
        warnings.append(
            "The uncertainty of the primary model's held-out AUROC could not be estimated, "
            "because the held-out set is too small or the score is perfect."
        )
    elif interval.low <= 0.5:
        warnings.append(
            "The primary model's held-out AUROC is not clearly better than chance: "
            "its 95% interval includes 0.5."
        )
    if primary.cross_validation.auroc_mean >= _NEAR_PERFECT_AUROC:
        warnings.append(
            "Cross-validated performance is almost perfect. With real data, first check for "
            "leakage, confounding with batch, and features derived from the label."
        )
    return warnings


_DISTRIBUTION_POINTS = 101


def _value_distribution(values: pd.DataFrame) -> list[float]:
    """Average percentile curve over the samples, the reference for quantile matching."""
    wanted = np.linspace(0.0, 1.0, _DISTRIBUTION_POINTS)
    rows = values.to_numpy(dtype=float)
    # A sample's own quantiles, so that missing values move no value to another position; a
    # sample with almost nothing measured says nothing about the shape and is left out.
    measured = rows[(~np.isnan(rows)).sum(axis=1) > 1]
    if not len(measured):
        return []
    curves = np.stack([np.nanquantile(row, wanted) for row in measured])
    return [float(value) for value in curves.mean(axis=0)]


def _percentiles(scores: Sequence[float]) -> list[float] | None:
    if not scores:
        return None
    return [float(value) for value in np.percentile(scores, np.arange(101))]


class BiomarkerDiscoveryEngine:
    kind: ClassVar[str] = "biomarker_discovery"
    modality: ClassVar[Modality] = Modality.TRANSCRIPTOMICS
    config_type: ClassVar[type[EngineConfig]] = BiomarkerConfig
    result_type: ClassVar[type[BaseModel]] = BiomarkerResult

    def run(self, config: BiomarkerConfig, inputs: EngineInputs) -> EngineOutput:
        manifest = inputs.manifest
        if manifest.measurement is None or manifest.metadata_columns is None:
            raise InvalidInputError("The dataset is not a transcriptomics dataset")
        inputs.report_stage("loading")
        reading: list[str] = []
        data = prepare(
            load_expression(manifest, inputs.files, reading),
            manifest.metadata_columns,
            manifest.measurement.value_scale,
            config.label_column,
            config.positive_class,
            config.negative_class,
        )
        data, aggregation = in_feature_space(data, config.feature_space, manifest, inputs.files)
        require_columns(
            data,
            [
                *config.categorical_covariates,
                *config.numeric_covariates,
                *config.subgroup_columns,
            ],
        )
        # Splitting first rejects cohorts that cannot be evaluated before any slow work.
        train, test = held_out_split(data, config.test_fraction, config.seed)
        folds = list(grouped_folds(subset(data, train), config.cv_folds, config.seed))

        inputs.report_stage("quality_control")
        quality = assess_quality(data, config.positive_class, config.negative_class)
        inputs.report_stage("statistics")
        differential = differential_analysis(
            data,
            config.false_discovery_rate,
            config.categorical_covariates,
            config.numeric_covariates,
        )

        fitted: list[FittedModel] = []
        for name in config.models:
            inputs.report_stage(f"training:{name}")
            fitted.append(train_and_evaluate(name, data, train, test, folds, config, inputs.n_jobs))
        # The held-out set must not influence this choice.
        best = max(fitted, key=lambda model: model.result.cross_validation.auroc_mean)

        inputs.report_stage("summarising")
        prior = np.full(len(test), data.labels.iloc[train].mean())
        result = BiomarkerResult(
            transformation=data.transformation,
            batch_correction=(
                "Each batch's shift was subtracted, estimated by least squares with the class "
                "kept in the model, inside every training fold and again on the whole training "
                "set for the model that scored the held-out samples"
                if config.remove_batch_effect
                else None
            ),
            gene_aggregation=aggregation,
            quality=quality,
            differential=differential,
            correlation=strongest_correlations(data.log2),
            pca=principal_components(
                data.log2,
                config.seed,
                classes=(config.positive_class, config.negative_class),
                labels=data.labels,
                batches=data.batches,
            ),
            expression_block=expression_block(
                data.log2,
                [feature.feature_id for feature in best.result.features],
                data.labels,
                (config.positive_class, config.negative_class),
                config.seed,
            ),
            split=SplitSummary(
                strategy="Stratified by class; all samples of a subject stay together",
                training_samples=[str(name) for name in data.log2.index[train]],
                test_samples=[str(name) for name in data.log2.index[test]],
            ),
            baseline=classification_metrics(
                data.labels.iloc[test],
                prior,
                data.subjects.iloc[test],
                config.bootstrap_samples,
                config.seed,
            ),
            models=[model.result for model in fitted],
            primary_model=best.result.name,
            candidates=_candidates(differential, best.result),
            warnings=reading
            + [issue.message for issue in quality.issues]
            + _performance_warnings(best.result),
            limitations=[*LIMITATIONS, _TUNED if config.tune else _UNTUNED],
        )
        fitting = subset(data, train)
        training_values = model_inputs(fitting, *covariate_columns(config))
        # What a score of this model means has to travel with it: the share of positives it was
        # fitted on is what lets another cohort be scored without using that cohort's own labels.
        prevalence = float(data.labels.iloc[train].mean())
        # Only where the dataset names subjects: without that, "subjects" are sample identifiers,
        # which two cohorts never share, and an overlap check on them would mean nothing.
        subjects = (
            subject_digests(data.subjects.iloc[train])
            if manifest.metadata_columns.subject_id
            else None
        )
        return EngineOutput(
            result,
            models=[
                self._trained(
                    model,
                    config,
                    inputs,
                    training_values,
                    fitting.log2,
                    subjects,
                    prevalence,
                    is_primary=model is best,
                )
                for model in fitted
            ],
            # Every tested feature, as a file beside the result rather than inside it.
            tables={"differential": differential.full_table_csv},
        )

    @staticmethod
    def _trained(
        model: FittedModel,
        config: BiomarkerConfig,
        inputs: EngineInputs,
        training_values: pd.DataFrame,
        training_log2: pd.DataFrame,
        training_subjects: list[str] | None,
        training_prevalence: float,
        *,
        is_primary: bool,
    ) -> TrainedModel:
        selected = selected_names(model.pipeline)
        measurement = inputs.manifest.measurement
        categorical, numeric = covariate_columns(config)
        context = {
            "dataset_id": inputs.manifest.dataset_id,
            # Digests of the subjects the model was fitted on, so that a later cohort can be
            # checked for the same people. None where the dataset names no subjects.
            "training_subjects": training_subjects,
            "value_scale": measurement.value_scale if measurement else None,
            # What a feature name means. A model fitted on genes can be applied to another
            # platform; one fitted on probe identifiers cannot.
            "feature_space": config.feature_space,
            # The share of the training samples that were positive.
            "training_prevalence": training_prevalence,
            # The percentiles of the scores the cross-validation gave samples while they were out
            # of the fitting fold: what this model's scores looked like on data it had not seen.
            "training_score_percentiles": _percentiles(model.out_of_fold_scores),
            # The distribution of the values themselves, so that a cohort measured by another
            # technology can be mapped onto it rather than compared across two quantities.
            "training_value_distribution": _value_distribution(training_log2),
            # Fitted on values a batch correction had been applied to. The offsets belong to
            # this cohort's batches and cannot travel, so a new cohort is scored uncorrected.
            "batch_corrected": config.remove_batch_effect,
            "label_column": config.label_column,
            "positive_class": config.positive_class,
            "negative_class": config.negative_class,
            "input_features": [str(name) for name in training_values.columns],
            # Needed to rebuild the same columns when the model is used on another cohort.
            "covariates": {"categorical": list(categorical), "numeric": list(numeric)},
            # One-hot covariate columns are not expression features, so they have no
            # reference distribution to compare a later cohort against.
            "selected_features": {
                name: {
                    "mean": float(training_values[name].mean()),
                    "sd": float(training_values[name].std()),
                }
                for name in selected
                if name in training_values.columns and not name.startswith(COVARIATE_PREFIX)
            },
        }
        return TrainedModel(
            name=model.result.name,
            estimator=model.pipeline,
            context=context,
            metrics=model.result.held_out.model_dump(mode="json"),
            is_primary=is_primary,
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        return render_training_report(BiomarkerResult.model_validate(result), manifest, provenance)

    def render_model_card(
        self,
        name: str,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
        validations: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    ) -> str:
        parsed = [
            (ExternalValidationResult.model_validate(outcome), origin)
            for outcome, origin in validations
        ]
        return render_model_card(
            name, BiomarkerResult.model_validate(result), manifest, provenance, parsed
        )
