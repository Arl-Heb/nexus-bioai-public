"""Test a trained model on an independent cohort."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.expression import load_expression
from nexus.datasets.manifest import DatasetManifest, Modality, ValueScale
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.biomarkers.evaluation import (
    classification_metrics,
    match_scores,
    subgroup_metrics,
)
from nexus.engines.biomarkers.modelling import positive_probability
from nexus.engines.biomarkers.preprocessing import (
    AnalysisData,
    in_feature_space,
    match_distribution,
    model_inputs,
    prepare,
    require_columns,
    subject_digests,
)
from nexus.engines.biomarkers.report import render_external_report
from nexus.engines.biomarkers.schemas import (
    ClassificationMetrics,
    ExternalValidationConfig,
    ExternalValidationResult,
    FeatureSpace,
)

LIMITATIONS = [
    "Exploratory research output. It is not clinically validated and must not guide "
    "diagnosis or treatment.",
    "One external cohort cannot establish that a model generalises.",
    "NEXUS checks that the dataset differs from the training dataset, and, where both name "
    "subjects, that none of the training subjects appear here. Where either names none, it "
    "cannot tell whether the same people were recruited into both.",
]
_SHIFT_THRESHOLD = 1.0
_LARGE_DROP = 0.1
# A model that orders a cohort this well, yet decides this badly at the 0.5 threshold, is telling
# us about its calibration rather than about the biology.
_ORDERS_WELL = 0.8
_DECIDES_WELL = 0.6


def _shared_subjects(
    context: Mapping[str, Any], manifest: DatasetManifest, data: AnalysisData
) -> int:
    """0 when either cohort doesn't name its subjects, so 0 doesn't prove there's no overlap."""
    trained_on = context.get("training_subjects")
    if not trained_on or manifest.metadata_columns is None:
        return 0
    if not manifest.metadata_columns.subject_id:
        return 0
    return len(set(subject_digests(data.subjects)) & set(trained_on))


def _at_matched_prevalence(
    context: Mapping[str, Any],
    data: AnalysisData,
    scores: npt.NDArray[np.float64],
    config: ExternalValidationConfig,
) -> ClassificationMetrics | None:
    """Use the cutoff that calls the same share positive as in training.

    Scores can rank a new cohort well and still sit at another level, which makes 0.5 useless. Never
    touches the labels, but does assume a similar share of positives.
    """
    prevalence = context.get("training_prevalence")
    if prevalence is None or not 0.0 < float(prevalence) < 1.0:
        return None
    threshold = float(np.quantile(scores, 1.0 - float(prevalence)))
    return classification_metrics(
        data.labels, scores, data.subjects, config.bootstrap_samples, config.seed, threshold
    )


class ExternalValidationEngine:
    kind: ClassVar[str] = "biomarker_external_validation"
    modality: ClassVar[Modality] = Modality.TRANSCRIPTOMICS
    config_type: ClassVar[type[EngineConfig]] = ExternalValidationConfig
    result_type: ClassVar[type[BaseModel]] = ExternalValidationResult

    def run(self, config: ExternalValidationConfig, inputs: EngineInputs) -> EngineOutput:
        manifest, model = inputs.manifest, inputs.model
        if manifest.measurement is None or manifest.metadata_columns is None:
            raise InvalidInputError("The dataset is not a transcriptomics dataset")
        if model is None:
            raise InvalidInputError("External validation needs a trained model")
        context = model.context
        if manifest.dataset_id == context["dataset_id"]:
            raise InvalidInputError("The model was trained on this dataset; use an independent one")
        trained_scale = ValueScale(context["value_scale"])
        here = manifest.measurement.value_scale
        # Everything goes to log2 first. Counts per million and intensities still aren't
        # comparable, so that stays refused.
        reference_values = context.get("training_value_distribution")
        if (here is ValueScale.COUNTS) != (trained_scale is ValueScale.COUNTS):
            if not config.match_distribution:
                raise InvalidInputError(
                    f"The model was trained on {trained_scale} values, which do not transform to "
                    f"the same quantity as {here} values. Set match_distribution to map this "
                    "cohort's values onto the distribution the model was fitted on, which keeps "
                    "the order of a sample's values and replaces the numbers."
                )
            if not reference_values:
                raise InvalidInputError(
                    "This model carries no distribution of its training values, so there is "
                    "nothing to map this cohort onto. Fit the model again to record one."
                )
        inputs.report_stage("loading")
        # Other groups name their columns differently. The result says which names were read.
        label_column = config.label_column or context["label_column"]
        positive = config.positive_class or context["positive_class"]
        negative = config.negative_class or context["negative_class"]
        if positive == negative:
            # Naming one side only, with the name the model uses for the other, used to leave
            # every sample on one side and die inside the metrics.
            both = config.positive_class is not None and config.negative_class is not None
            raise InvalidInputError(
                f"The positive and negative class both read as {positive!r}, because "
                + (
                    "both were given that value"
                    if both
                    else "one was given here and the other taken from the model, which calls it "
                    "the same"
                )
                + ". Name both classes for this cohort, or neither, so the contrast has two sides."
            )
        reading: list[str] = []
        data = prepare(
            load_expression(manifest, inputs.files, reading),
            manifest.metadata_columns,
            manifest.measurement.value_scale,
            label_column,
            positive,
            negative,
        )
        # The model's own feature space, not a choice to be made here: a model fitted on genes can
        # only be applied to genes, and one fitted on this platform's probes only to those probes.
        space = FeatureSpace(context.get("feature_space", FeatureSpace.FEATURE))
        data, aggregation = in_feature_space(data, space, manifest, inputs.files)
        require_columns(data, config.subgroup_columns)
        shared = _shared_subjects(context, manifest, data)
        if shared and not config.allow_shared_subjects:
            raise InvalidInputError(
                f"{shared} of this cohort's {data.subjects.nunique()} subjects were in the "
                "training cohort, so this is not an independent evaluation. Set "
                "allow_shared_subjects to evaluate anyway, which records the overlap in the "
                "result and the report."
            )
        selected = context["selected_features"]
        # Reference statistics for the shift check cover only features this cohort carries.
        absent = sorted(set(selected) - set(data.log2.columns))
        if absent and not config.allow_missing_features:
            raise InvalidInputError(
                f"{len(absent)} features used by the model are absent, including {absent[0]}. "
                "Set allow_missing_features to fill them with the training cohort's medians, "
                "which the result and the report then state."
            )
        matched_values = False
        if config.match_distribution:
            if not reference_values:
                raise InvalidInputError(
                    "This model carries no distribution of its training values. Fit it again."
                )
            data = replace(data, log2=match_distribution(data.log2, reference_values))
            matched_values = True

        inputs.report_stage("evaluating")
        expected = context.get("covariates") or {"categorical": [], "numeric": []}
        require_columns(data, [*expected["categorical"], *expected["numeric"]])
        prepared = model_inputs(data, expected["categorical"], expected["numeric"])
        # Absent features that the model does not use are filled by its own imputer.
        values = prepared.reindex(columns=context["input_features"])
        absent_unselected = int((~values.columns.isin(prepared.columns)).sum())
        scores = positive_probability(model.estimator, values)
        external = classification_metrics(
            data.labels,
            scores,
            data.subjects,
            config.bootstrap_samples,
            config.seed,
        )
        present = {name: reference for name, reference in selected.items() if name not in absent}
        matched = _at_matched_prevalence(context, data, scores, config)
        reference = context.get("training_score_percentiles")
        matching = match_scores(data.labels, scores, reference)[1] if reference else None
        means = data.log2[list(present)].mean()
        shifted = [
            name
            for name, reference in present.items()
            if abs(means[name] - reference["mean"]) > _SHIFT_THRESHOLD * reference["sd"]
        ]
        internal = float(model.metrics["auroc"])
        warnings = list(reading)
        if matched_values:
            warnings.append(
                "This cohort's values were mapped onto the training cohort's distribution, so "
                "only the order of each sample's values was carried across. A difference "
                "between the two cohorts in how strongly a gene is measured, rather than in "
                "where it sits among the others, is lost by this and cannot be recovered."
            )
        if here is not trained_scale:
            warnings.append(
                f"This cohort's values are on the {here} scale and the model was trained on "
                f"{trained_scale} values. Both were brought to log2, but the two studies were "
                "processed differently, so some of any difference in score is processing."
            )
        if shared:
            warnings.append(
                f"{shared} subjects of this cohort were in the training cohort, so the score "
                "below is partly a measure of how well the model remembers those people."
            )
        if absent:
            warnings.append(
                f"{len(absent)} of the {len(selected)} features the model selected are not in "
                "this cohort, so they were filled with the training cohort's medians and the "
                "model is predicting without them."
            )
        if shifted:
            warnings.append(
                f"{len(shifted)} model features have a mean more than one training standard "
                "deviation away from the training cohort, which suggests a cohort or batch shift."
            )
        # Good ranking but bad calibration: AUROC looks fine while nearly everyone lands on one
        # side of 0.5.
        if external.auroc >= _ORDERS_WELL and external.balanced_accuracy < _DECIDES_WELL:
            warnings.append(
                f"The model orders this cohort well (AUROC {external.auroc:.3f}) but decides "
                f"poorly at the 0.5 threshold (balanced accuracy "
                f"{external.balanced_accuracy:.3f}), so its scores are shifted here: the ranking "
                "transfers, the calibration does not. The report also scores it at a threshold "
                "taken from this cohort's own scores, which is the honest way to use it here."
            )
        if internal - external.auroc > _LARGE_DROP:
            warnings.append("AUROC is more than 0.1 lower than on the internal held-out set.")
        if context.get("batch_corrected"):
            warnings.append(
                "The model was fitted on values with its own cohort's batch shifts taken out. "
                "Those offsets belong to those batches, so this cohort is scored as it is; a "
                "shift between the cohorts is therefore part of what is measured here."
            )
        if data.log2[list(present)].isna().to_numpy().any():
            warnings.append("Missing values were filled with medians from the training cohort.")
        return EngineOutput(
            ExternalValidationResult(
                model_id=config.model_id,
                model_name=model.name,
                training_dataset=context["dataset_id"],
                transformation=data.transformation,
                internal_auroc=internal,
                gene_aggregation=aggregation,
                external=external,
                at_matched_prevalence=matched,
                score_matching=matching,
                values_matched=matched_values,
                labels_read_as=(
                    f"{label_column}: {positive} against {negative}"
                    + (
                        ""
                        if (label_column, positive, negative)
                        == (
                            context["label_column"],
                            context["positive_class"],
                            context["negative_class"],
                        )
                        else (
                            f" (the model was trained on {context['label_column']}: "
                            f"{context['positive_class']} against {context['negative_class']})"
                        )
                    )
                ),
                subgroups=subgroup_metrics(
                    data.labels, scores, data.metadata, config.subgroup_columns
                ),
                shared_subjects=shared,
                absent_unselected_features=absent_unselected,
                absent_selected_features=absent,
                shifted_features=shifted,
                warnings=warnings,
                limitations=LIMITATIONS,
            )
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = ExternalValidationResult.model_validate(result)
        return render_external_report(parsed, manifest, provenance)
