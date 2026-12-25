from collections.abc import Mapping, Sequence
from typing import Any

from nexus.datasets.manifest import DatasetManifest
from nexus.engines.biomarkers.schemas import (
    BiomarkerResult,
    ClassificationMetrics,
    ExternalValidationResult,
    ModelResult,
    SubgroupMetrics,
)
from nexus.engines.reporting import (
    BANNER,
    agree,
    bullets,
    dataset_section,
    escape,
    many,
    number,
    reproducibility_section,
    table,
)

_REPORTED_FEATURES = 20


def _auroc(metrics: ClassificationMetrics) -> str:
    interval = metrics.auroc_ci95
    if interval is None:
        return number(metrics.auroc)
    return f"{number(metrics.auroc)} ({number(interval.low)} to {number(interval.high)})"


def _tuning_cell(model: ModelResult) -> str:
    if model.tuning is None:
        return "not tuned"
    chosen = ", ".join(f"{key}={value}" for key, value in sorted(model.tuning.chosen.items()))
    distinct = {tuple(sorted(fold.items())) for fold in model.tuning.chosen_by_fold}
    stability = "" if len(distinct) <= 1 else f" (folds disagreed: {len(distinct)} choices)"
    return escape(chosen + stability)


def _metrics_table(rows: Mapping[str, ClassificationMetrics]) -> list[str]:
    header = ["Model", "AUROC (95% CI)", "AUPRC", "Accuracy", "Precision", "Recall",
              "Specificity", "F1", "Brier", "TP/FP/TN/FN"]  # fmt: skip
    body = []
    for name, metrics in rows.items():
        matrix = metrics.confusion_matrix
        plain = [metrics.auprc, metrics.accuracy, metrics.precision, metrics.recall,
                 metrics.specificity, metrics.f1, metrics.brier_score]  # fmt: skip
        body.append(
            [
                name,
                _auroc(metrics),
                *(number(value) for value in plain),
                f"{matrix.true_positive}/{matrix.false_positive}"
                f"/{matrix.true_negative}/{matrix.false_negative}",
            ]
        )
    return table(header, body)


def _threshold_section(name: str, metrics: ClassificationMetrics) -> list[str]:
    if not metrics.threshold_sweep:
        return []
    marked = {
        round(metrics.threshold, 4): "in use",
        **(
            {round(metrics.best_threshold_balanced_accuracy, 4): "best balanced accuracy"}
            if metrics.best_threshold_balanced_accuracy is not None
            else {}
        ),
    }
    if metrics.best_threshold_f1 is not None:
        key = round(metrics.best_threshold_f1, 4)
        marked[key] = f"{marked[key]}, best F1" if key in marked else "best F1"
    rows = [
        row
        for row in metrics.threshold_sweep
        if round(row.threshold, 4) in marked
        or abs(row.threshold * 10 - round(row.threshold * 10)) < 1e-9
    ]
    return [
        "### Choosing a threshold",
        "",
        f"The same scores from **{escape(name)}**, decided at other thresholds. The best rows are "
        "the best on these samples, which is optimistic: a threshold chosen on the samples it is "
        "then measured on flatters itself, so treat them as the range worth testing rather than a "
        "setting to adopt.",
        "",
        *table(
            [
                "Threshold",
                "Called positive",
                "Accuracy",
                "Balanced",
                "Precision",
                "Recall",
                "Specificity",
                "F1",
                "Note",
            ],
            [
                [
                    number(row.threshold, 2),
                    str(row.predicted_positive),
                    number(row.accuracy),
                    number(row.balanced_accuracy),
                    number(row.precision),
                    number(row.recall),
                    number(row.specificity),
                    number(row.f1),
                    marked.get(round(row.threshold, 4), ""),
                ]
                for row in rows
            ],
        ),
    ]


def _subgroup_section(rows: Mapping[str, Sequence[SubgroupMetrics]]) -> list[str]:
    body = [
        [
            escape(name),
            f"{escape(group.column)} = {escape(group.value)}",
            f"{group.sample_count} ({group.positive_count})",
            number(group.auroc),
            number(group.accuracy),
            number(group.recall),
            number(group.specificity),
        ]
        for name, groups in rows.items()
        for group in groups
    ]
    if not body:
        return []
    return [
        "### Subgroups",
        "",
        "Subgroups are small, so differences between them are often chance. AUROC is left out when "
        "a class has fewer than five samples.",
        "",
        *table(
            [
                "Model",
                "Subgroup",
                "Samples (positive)",
                "AUROC",
                "Accuracy",
                "Recall",
                "Specificity",
            ],
            body,
        ),
    ]


def render_training_report(
    result: BiomarkerResult, manifest: DatasetManifest, provenance: Mapping[str, Any]
) -> str:
    quality, differential = result.quality, result.differential
    classes = ", ".join(f"{escape(name)}: {n}" for name, n in quality.class_counts.items())
    association = quality.batch_label_association
    lines = [
        "# Biomarker discovery report",
        "",
        BANNER,
        "",
        *dataset_section(manifest, provenance),
        "## Quality control",
        "",
        *bullets(
            [
                f"{quality.sample_count} samples from {quality.subject_count} subjects "
                f"({classes}) and {quality.feature_count} features",
                f"Missing values: {quality.missing_fraction:.2%}",
                f"Features without variance: {quality.zero_variance_features}",
                f"Outlying samples: {sum(sample.outlier for sample in quality.samples)}",
                f"Batch and label association (Cramér's V): {number(association)}",
            ]
        ),
        "## Preprocessing and methods",
        "",
        *bullets(
            [
                f"Transformation: {result.transformation}",
                *(
                    [f"Batch correction: {result.batch_correction}"]
                    if result.batch_correction
                    else []
                ),
                *(
                    [
                        f"Features collapsed onto {result.gene_aggregation.genes} genes by the "
                        f"{result.gene_aggregation.method}, from "
                        f"{result.gene_aggregation.features_used} features; "
                        f"{result.gene_aggregation.features_without_gene} had no gene and "
                        f"{result.gene_aggregation.features_with_several_genes} measured several, "
                        "so they were left out"
                    ]
                    if result.gene_aggregation
                    else []
                ),
                f"Differential analysis: {differential.method}, {differential.positive_units} "
                f"against {differential.negative_units} subjects",
                f"Adjusted for: {escape(differential.adjusted_for or 'nothing')}",
                f"Evaluation split: {result.split.strategy}. "
                f"{len(result.split.training_samples)} training and "
                f"{len(result.split.test_samples)} held-out samples",
                "Median imputation, removal of constant features, univariate feature selection "
                "and scaling were fitted inside each training fold only",
                "The primary model was chosen by cross-validation, without using held-out samples",
            ]
        ),
        "Statistical assumptions:",
        "",
        *bullets(differential.assumptions),
        "## Model results",
        "",
        "Cross-validation on the training samples:",
        "",
        *table(
            ["Model", "Mean AUROC", "SD", "Mean AUPRC", "Chosen hyperparameters"],
            [
                [
                    model.name,
                    number(model.cross_validation.auroc_mean),
                    number(model.cross_validation.auroc_sd),
                    number(model.cross_validation.auprc_mean),
                    _tuning_cell(model),
                ]
                for model in result.models
            ],
        ),
        f"Held-out samples (prevalence {number(result.baseline.prevalence)}). "
        f"Primary model: **{result.primary_model}**.",
        "",
        *_metrics_table(
            {
                "baseline (prevalence)": result.baseline,
                **{model.name: model.held_out for model in result.models},
            }
        ),
        *_threshold_section(
            result.primary_model,
            next(model.held_out for model in result.models if model.name == result.primary_model),
        ),
        *_subgroup_section({model.name: model.subgroups for model in result.models}),
        "## Candidate features for follow-up research",
        "",
        f"{differential.significant_features} of {differential.tested_features} tested features "
        f"differ at a false discovery rate of {differential.false_discovery_rate:g}. "
        "The table lists the features used by the primary model.",
        "",
        *(
            [
                f"The result carries the {len(differential.features)} most significant features; "
                f"the other {many(differential.features_in_table_only, 'tested feature')} "
                f"{agree(differential.features_in_table_only, 'is', 'are')} in the "
                "run's `differential` table, served as CSV at "
                "`/api/v1/runs/{run_id}/tables/differential.csv`.",
                "",
            ]
            if differential.features_in_table_only
            else []
        ),
        *table(
            [
                "Feature",
                "log2 fold change",
                "Hedges' g",
                "q-value",
                "Selected in folds",
                "Permutation importance",
            ],
            [
                [
                    escape(candidate.feature_id),
                    number(candidate.log2_fold_change),
                    number(candidate.hedges_g),
                    number(candidate.q_value),
                    f"{candidate.selection_frequency:.0%}",
                    number(candidate.permutation_importance),
                ]
                for candidate in result.candidates[:_REPORTED_FEATURES]
            ],
        ),
        *(
            [
                "Permutation importance is not given: it is an AUROC lost, and a held-out class "
                "here holds fewer than five samples, which is too few for an AUROC either way.",
                "",
            ]
            if any(candidate.permutation_importance is None for candidate in result.candidates)
            else []
        ),
        "## Warnings",
        "",
        *bullets(escape(warning) for warning in result.warnings),
        "## Limitations",
        "",
        *bullets(result.limitations),
        *reproducibility_section(provenance),
    ]
    return "\n".join(lines)


def render_external_report(
    result: ExternalValidationResult, manifest: DatasetManifest, provenance: Mapping[str, Any]
) -> str:
    lines = [
        "# External validation report",
        "",
        BANNER,
        "",
        *dataset_section(manifest, provenance),
        "## Model",
        "",
        *bullets(
            [
                f"Model: {result.model_name}, `{result.model_id}`",
                f"Trained on: `{result.training_dataset}`",
                f"Transformation: {result.transformation}",
                "The model was applied unchanged; nothing was fitted to this dataset",
                *(
                    [
                        f"This cohort's features were collapsed onto "
                        f"{result.gene_aggregation.genes} genes, because the model was fitted on "
                        "genes rather than on one platform's features"
                    ]
                    if result.gene_aggregation
                    else []
                ),
                *(
                    [
                        "Every sample's values were mapped onto the distribution the training "
                        "cohort had, by rank within the sample. Only the order of a sample's "
                        "values crossed over; the numbers the model saw are the training "
                        "cohort's own"
                    ]
                    if result.values_matched
                    else []
                ),
                f"Label read from: {escape(result.labels_read_as)}",
                (
                    f"Subjects shared with the training cohort: {result.shared_subjects}"
                    if result.shared_subjects
                    else "No subject of the training cohort appears here, or neither cohort "
                    "names its subjects"
                ),
            ]
        ),
        "## Results",
        "",
        f"Internal held-out AUROC: {number(result.internal_auroc)}. External samples: "
        f"{result.external.sample_count}, prevalence {number(result.external.prevalence)}.",
        "",
        *_metrics_table(
            {
                f"{result.model_name} at the fitted threshold "
                f"{number(result.external.threshold)}": result.external,
                **(
                    {
                        f"{result.model_name} at this cohort's own threshold "
                        f"{number(result.at_matched_prevalence.threshold)}": (
                            result.at_matched_prevalence
                        )
                    }
                    if result.at_matched_prevalence
                    else {}
                ),
            }
        ),
        *(
            [
                "The second row decides at the score that leaves the same share of this cohort "
                "positive as the training cohort had. It uses this cohort's scores, which need no "
                "labels, and assumes the two cohorts hold a similar share of positives. Where that "
                "assumption is wrong the threshold is wrong with it, so both rows are given.",
                "",
            ]
            if result.at_matched_prevalence
            else []
        ),
        *(
            [
                "### Probabilities",
                "",
                *bullets(
                    [
                        f"Median probability here: {number(result.score_matching.median_before)}; "
                        f"mapped onto the model's own training scores: "
                        f"{number(result.score_matching.median_after)}",
                        f"Brier score {number(result.score_matching.brier_before)} before the "
                        f"mapping, {number(result.score_matching.brier_after)} after",
                        f"Method: {escape(result.score_matching.method)}",
                        "The mapping changes no ordering, uses no label of this cohort, and does "
                        "not make a probability true. It makes one comparable with the "
                        "probabilities this model reported in training.",
                    ]
                ),
            ]
            if result.score_matching
            else []
        ),
        *_threshold_section(result.model_name, result.external),
        *_subgroup_section({result.model_name: result.subgroups}),
        "## Warnings",
        "",
        *bullets(escape(warning) for warning in result.warnings),
        "## Limitations",
        "",
        *bullets(result.limitations),
        *reproducibility_section(provenance),
    ]
    return "\n".join(lines)


def render_model_card(
    name: str,
    result: BiomarkerResult,
    manifest: DatasetManifest,
    provenance: Mapping[str, Any],
    validations: Sequence[tuple[ExternalValidationResult, Mapping[str, Any]]],
) -> str:
    """`validations` pairs each result with its provenance."""
    model = next(model for model in result.models if model.name == name)
    config = provenance["config"]
    classes = f"{escape(config['positive_class'])} against {escape(config['negative_class'])}"
    external = {
        f"{provenance['dataset']['dataset_id']}, version {provenance['dataset']['version']}": (
            validation.external
        )
        for validation, provenance in validations
    }
    lines = [
        f"# Model card: {name}",
        "",
        BANNER,
        "",
        "## Purpose",
        "",
        *bullets(
            [
                f"Predicts `{escape(config['label_column'])}`: {classes}, from gene expression",
                "Intended use: research on this question, and as a baseline for other models",
                "Prohibited uses: diagnosis, treatment decisions, risk prediction for individual "
                "people, or any other clinical use",
            ]
        ),
        *dataset_section(manifest, provenance),
        "## Training",
        "",
        *bullets(
            [
                f"{len(result.split.training_samples)} training samples. {result.split.strategy}",
                f"Transformation: {result.transformation}",
                *(
                    [f"Batch correction: {result.batch_correction}"]
                    if result.batch_correction
                    else []
                ),
                *(
                    [
                        f"Features collapsed onto {result.gene_aggregation.genes} genes by the "
                        f"{result.gene_aggregation.method}, from "
                        f"{result.gene_aggregation.features_used} features; "
                        f"{result.gene_aggregation.features_without_gene} had no gene and "
                        f"{result.gene_aggregation.features_with_several_genes} measured several, "
                        "so they were left out"
                    ]
                    if result.gene_aggregation
                    else []
                ),
                "Median imputation, removal of constant features, univariate selection and "
                "scaling, all fitted on training samples only",
                *(
                    f"`{key}`: {escape(value)}"
                    for key, value in sorted(model.hyperparameters.items())
                ),
                *(
                    [
                        f"Hyperparameters chosen by a {model.tuning.inner_folds}-fold inner loop "
                        f"from {model.tuning.candidates} candidates, separately in every outer "
                        "fold"
                    ]
                    if model.tuning
                    else ["Hyperparameters were not tuned"]
                ),
                f"Primary model of its run: {'yes' if name == result.primary_model else 'no'}",
            ]
        ),
        "## Performance",
        "",
        f"Cross-validated AUROC on the training samples: "
        f"{number(model.cross_validation.auroc_mean)} "
        f"(SD {number(model.cross_validation.auroc_sd)}).",
        "",
        *_metrics_table({"internal held-out": model.held_out, **external}),
        *([] if external else ["**No external validation has been run for this model.**", ""]),
        *_subgroup_section({"internal held-out": model.subgroups}),
        "## Known failure modes and limitations",
        "",
        *bullets(
            [
                "Needs values on the same scale, processed in the same way, as the training data. "
                "Differences between cohorts or batches can make predictions wrong",
                "Refuses data that lacks any of the features it uses",
                "Predicted probabilities reflect the share of positive samples in training",
                *(escape(warning) for warning in result.warnings),
                *result.limitations,
            ]
        ),
        *reproducibility_section(provenance),
    ]
    return "\n".join(lines)
