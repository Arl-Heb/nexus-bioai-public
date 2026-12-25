from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, model_validator

from nexus.datasets.checks import Issue
from nexus.datasets.features import GeneAggregation
from nexus.engines.base import EngineConfig

ModelName = Literal["logistic_regression", "random_forest", "gradient_boosting"]
Label = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class FeatureSpace(StrEnum):
    """What a column stands for: a probe or a gene."""

    FEATURE = "feature"
    GENE_SYMBOL = "gene_symbol"
    # The Entrez gene id, which unlike a symbol is not renamed between annotation builds.
    ENTREZ_GENE = "entrez_gene"


class BiomarkerConfig(EngineConfig):
    label_column: Label = Field(description="Metadata column holding the group each sample is in")
    positive_class: Label = Field(description="Value in that column counted as the case group")
    negative_class: Label = Field(description="Value counted as the comparison group")
    feature_space: FeatureSpace = Field(
        default=FeatureSpace.FEATURE,
        description=(
            "Analyse the matrix as it is, or collapse its features onto the gene symbols or the "
            "Entrez gene ids in the dataset's feature annotation, which is what lets two "
            "platforms be compared. An id outlasts a renamed symbol, so it is the safer of the "
            "two where the annotations were built years apart"
        ),
    )
    models: list[ModelName] = Field(
        default=["logistic_regression", "random_forest", "gradient_boosting"],
        min_length=1,
        description="Classifiers to fit; each is reported on the same held-out samples",
    )
    test_fraction: float = Field(
        default=0.25,
        ge=0.1,
        le=0.5,
        description="Share of the samples held back and not seen by any fitting or selection",
    )
    cv_folds: int = Field(
        default=5, ge=2, le=10, description="Folds of the cross-validation on the fitting samples"
    )
    model_covariates: bool = Field(
        default=False,
        description=(
            "Give the models the covariate columns as extra features, so that they can "
            "condition on batch instead of learning it"
        ),
    )
    remove_batch_effect: bool = Field(
        default=False,
        description=(
            "Take each batch's shift out of the values before fitting, estimated inside every "
            "training fold with the class kept in the model. Needs the dataset to name a batch "
            "column. A sample in a batch no fitting row belonged to is left as it is"
        ),
    )
    tune: bool = Field(
        default=False,
        description="Choose hyperparameters by cross-validation inside each training fold",
    )
    inner_folds: int = Field(
        default=3, ge=2, le=10, description="Folds of the inner loop, used only when tuning"
    )
    selected_features: int = Field(
        default=20, ge=1, le=1000, description="Features kept inside each training fold"
    )
    categorical_covariates: list[Label] = Field(
        default=[],
        max_length=10,
        description="Metadata columns, such as the batch, to adjust the differential analysis for",
    )
    numeric_covariates: list[Label] = Field(
        default=[], max_length=10, description="As above, for numbers such as age"
    )
    subgroup_columns: list[Label] = Field(
        default=[], max_length=10, description="Metadata columns to report held-out metrics by"
    )
    false_discovery_rate: float = Field(
        default=0.05,
        gt=0,
        lt=1,
        description="Share of the reported features allowed to be false, controlled by Benjamini "
        "and Hochberg",
    )
    bootstrap_samples: int = Field(
        default=1000,
        ge=100,
        le=5000,
        description="Resamples behind each interval; more narrows nothing, it steadies the ends",
    )
    permutation_repeats: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Times the labels are shuffled to see what this data scores with no signal "
        "in it",
    )
    logistic_alpha: float = Field(default=1.0, gt=0, le=1e6, description="L2 penalty strength")
    forest_trees: int = Field(default=300, ge=10, le=2000, description="Trees in the random forest")
    boosting_rounds: int = Field(
        default=100, ge=10, le=1000, description="Boosting rounds in the gradient boosting model"
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=2**32 - 1,
        description="Seed for the splits, the resampling and the models; same seed, same answer",
    )

    @model_validator(mode="after")
    def _distinct(self) -> "BiomarkerConfig":
        if self.positive_class == self.negative_class:
            raise ValueError("positive_class and negative_class must differ")
        if len(set(self.models)) != len(self.models):
            raise ValueError("models must not repeat")
        covariates = [*self.categorical_covariates, *self.numeric_covariates]
        if len(set(covariates)) != len(covariates):
            raise ValueError("covariates must not repeat")
        if self.label_column in [*covariates, *self.subgroup_columns]:
            raise ValueError("the label cannot also be a covariate or a subgroup")
        return self


class ScoreMatching(BaseModel):
    """Effect of mapping scores onto the training distribution."""

    method: str
    brier_before: float = Field(description="Brier score of the model's own probabilities here")
    brier_after: float = Field(description="Brier score once the scores are mapped")
    median_before: float
    median_after: float
    calibration: list["CalibrationBin"] = Field(
        default=[], description="Observed fraction against mapped probability, in five bins"
    )


class ExternalValidationConfig(EngineConfig):
    model_id: UUID = Field(description="The finished run whose model is to be tried on this cohort")
    subgroup_columns: list[Label] = Field(
        default=[], max_length=10, description="Metadata columns to report the metrics by as well"
    )
    label_column: Label | None = Field(
        default=None,
        description="Column holding the label here, when this cohort names it differently",
    )
    positive_class: Label | None = Field(
        default=None, description="As above, for the value that marks the positive class here"
    )
    negative_class: Label | None = Field(
        default=None, description="As above, for the negative class"
    )
    allow_missing_features: bool = Field(
        default=False,
        description=(
            "Evaluate even when features the model selected are absent here, which an older or "
            "smaller platform often is. Each absent feature is filled with the median of the "
            "training cohort, so the model is partly blind and the result says how blind"
        ),
    )
    match_distribution: bool = Field(
        default=False,
        description=(
            "Map every sample's values onto the distribution the training cohort's samples had, "
            "by rank within the sample. This is what lets a cohort measured by another "
            "technology be scored at all, and it keeps only the ordering of the values: the "
            "numbers themselves are replaced"
        ),
    )
    allow_shared_subjects: bool = Field(
        default=False,
        description=(
            "Evaluate even when subjects of the training cohort appear in this one, which makes "
            "the result a measure of recall rather than of generalisation"
        ),
    )
    bootstrap_samples: int = Field(
        default=1000, ge=100, le=5000, description="Resamples behind each interval"
    )
    seed: int = Field(
        default=0, ge=0, le=2**32 - 1, description="Seed for the resampling; same seed, same answer"
    )


class Quantiles(BaseModel):
    minimum: float
    lower_quartile: float
    median: float
    upper_quartile: float
    maximum: float


class SampleQuality(BaseModel):
    sample_id: str
    missing_fraction: float
    zero_fraction: float
    median_expression: float
    outlier: bool = Field(
        description="This sample's median value sits more than 3.5 modified z-scores from the "
        "cohort's, by Iglewicz and Hoaglin's rule. A sample to look at, not one to drop"
    )


class GroupBatchCount(BaseModel):
    batch: str
    group: str
    samples: int


class QualityReport(BaseModel):
    sample_count: int
    subject_count: int
    feature_count: int
    class_counts: dict[str, int]
    missing_fraction: float
    zero_variance_features: int
    duplicate_profile_samples: list[str]
    feature_mean_distribution: Quantiles
    feature_sd_distribution: Quantiles
    batch_label_association: float | None = Field(description="Cramér's V; 1 is confounded")
    group_batch_counts: list[GroupBatchCount] = Field(
        default=[], description="Samples in each batch and group; empty when no batch is named"
    )
    samples: list[SampleQuality]
    issues: list[Issue]


class FeatureStatistic(BaseModel):
    feature_id: str
    mean_positive: float | None
    mean_negative: float | None
    log2_fold_change: float | None
    ci_low: float | None
    ci_high: float | None
    hedges_g: float | None = Field(description="Adjusted for covariates if there are any")
    p_value: float | None
    q_value: float | None


class DifferentialResult(BaseModel):
    method: str
    adjusted_for: list[str] = []
    positive_units: int
    negative_units: int
    tested_features: int
    significant_features: int
    false_discovery_rate: float
    assumptions: list[str]
    features: list[FeatureStatistic] = Field(
        description=(
            "The most significant features, most significant first, capped at REPORTED_FEATURES. "
            "Every tested feature is in the run's differential.csv table."
        )
    )
    features_in_table_only: int = Field(
        default=0, description="Tested features left out of this list and kept only in the table"
    )
    # Carried out for the run to save as a file. Not part of the stored result.
    full_table_csv: bytes = Field(default=b"", exclude=True, repr=False)


class CorrelatedPair(BaseModel):
    feature_a: str
    feature_b: str
    pearson_r: float


class CorrelationResult(BaseModel):
    features_considered: int = Field(
        description=(
            "Features the pairs were chosen among: the most variable ones, not every feature "
            "measured"
        )
    )
    strongest_pairs: list[CorrelatedPair] = Field(
        description=(
            "The most correlated pairs of those features. A pair elsewhere in the dataset can "
            "be stronger; nothing here was tested against a null."
        )
    )


class PcaResult(BaseModel):
    explained_variance_ratio: list[float]
    sample_ids: list[str]
    coordinates: list[list[float]]
    groups: list[str] = Field(
        default=[],
        description=(
            "The class of each sample, in the order of sample_ids, so a plot can colour a point "
            "without the metadata beside it"
        ),
    )
    batches: list[str] = Field(
        default=[],
        description=(
            "The batch of each sample, in the same order, where the dataset names one. Colouring "
            "the same projection by batch instead of class is how a batch effect shows itself"
        ),
    )


class ExpressionBlock(BaseModel):
    features: list[str] = Field(description="Row order, features that cluster together adjacent")
    sample_ids: list[str] = Field(description="Column order, from the same kind of clustering")
    groups: list[str] = Field(description="The class of each sample, in the column order")
    values: list[list[float]] = Field(
        description="One row per feature, one column per sample, in the orders above"
    )
    scale: str = Field(
        description="What a value means, since a heatmap colour is meaningless without it"
    )
    source: str = Field(description="Which samples these are and what was done to them")
    sampled_from: int | None = Field(
        default=None,
        description=(
            "Set only when the block holds a random subset of the samples, to the number it was "
            "drawn from. The analysis itself always uses every sample"
        ),
    )


class Interval(BaseModel):
    low: float
    high: float


class ConfusionMatrix(BaseModel):
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


class CalibrationBin(BaseModel):
    mean_predicted: float
    observed_fraction: float


class RocPoint(BaseModel):
    threshold: float
    false_positive_rate: float
    recall: float


class PrecisionRecallPoint(BaseModel):
    threshold: float
    recall: float
    precision: float


class ThresholdRow(BaseModel):
    threshold: float
    predicted_positive: int
    accuracy: float
    balanced_accuracy: float
    precision: float | None = Field(description="None when nothing was predicted positive")
    recall: float
    specificity: float
    f1: float


class ClassificationMetrics(BaseModel):
    threshold: float = Field(
        default=0.5, description="The score at or above which a sample counts as positive"
    )
    sample_count: int
    accuracy: float
    balanced_accuracy: float
    precision: float | None = Field(description="None when nothing was predicted positive")
    recall: float
    specificity: float
    f1: float
    auroc: float
    auroc_ci95: Interval | None
    auprc: float
    prevalence: float
    brier_score: float
    confusion_matrix: ConfusionMatrix
    calibration: list[CalibrationBin]
    roc_curve: list[RocPoint] = Field(
        default=[],
        description=(
            "The curve AUROC summarises. Reduced to at most 200 points for drawing, keeping both "
            "ends and the operating threshold; distinct_thresholds says how many it came from"
        ),
    )
    precision_recall_curve: list[PrecisionRecallPoint] = Field(
        default=[], description="The curve AUPRC summarises, reduced the same way"
    )
    threshold_sweep: list[ThresholdRow] = Field(
        default=[],
        description=(
            "What each of a grid of thresholds would have decided, so a threshold can be chosen "
            "with the cost of each mistake in view rather than left at 0.5"
        ),
    )
    distinct_thresholds: int = Field(
        default=0, description="Distinct scores the curves were computed from, before reduction"
    )
    best_threshold_balanced_accuracy: float | None = Field(
        default=None,
        description=(
            "The threshold in the sweep with the highest balanced accuracy. Chosen on these same "
            "samples, so it is optimistic unless they were held out from the choice"
        ),
    )
    best_threshold_f1: float | None = Field(
        default=None,
        description="The threshold in the sweep with the highest F1, chosen the same way",
    )


class SubgroupMetrics(BaseModel):
    column: str
    value: str
    sample_count: int
    positive_count: int
    accuracy: float
    recall: float | None = Field(description="None without positive samples")
    specificity: float | None = Field(description="None without negative samples")
    auroc: float | None = Field(description="None when either class has fewer than five samples")


class TuningResult(BaseModel):
    inner_folds: int
    candidates: int = Field(description="Hyperparameter combinations tried in every inner loop")
    chosen: dict[str, int | float | str] = Field(description="Chosen for the final model")
    chosen_by_fold: list[dict[str, int | float | str]] = Field(
        description="Chosen inside each outer fold. Disagreement means the choice is unstable."
    )


class CrossValidationResult(BaseModel):
    folds: int
    auroc_mean: float
    auroc_sd: float
    auprc_mean: float
    auroc_by_fold: list[float]


class FeatureImportance(BaseModel):
    feature_id: str
    native_importance: float = Field(description="Coefficient, or impurity decrease for trees")
    permutation_importance: float | None = Field(
        description=(
            "Mean drop in held-out AUROC when this feature's values are shuffled. None where a "
            "held-out class holds fewer than five samples, which is the same floor the engine "
            "uses for an AUROC itself"
        )
    )
    permutation_sd: float | None = Field(
        default=None, description="Spread of that drop over the repeats; None where it is"
    )
    selection_frequency: float = Field(description="Share of CV folds that selected the feature")


class ModelResult(BaseModel):
    name: ModelName
    hyperparameters: dict[str, int | float | str]
    cross_validation: CrossValidationResult
    tuning: TuningResult | None = None
    held_out: ClassificationMetrics
    subgroups: list[SubgroupMetrics] = []
    features: list[FeatureImportance]
    samples_in_unseen_batches: int = Field(
        default=0,
        description=(
            "Rows scored without a batch correction, because no fitting row shared their batch"
        ),
    )


class SplitSummary(BaseModel):
    strategy: str
    training_samples: list[str]
    test_samples: list[str]


class Candidate(BaseModel):
    """Worth following up. Not a validated biomarker."""

    feature_id: str
    log2_fold_change: float | None
    hedges_g: float | None
    q_value: float | None
    selection_frequency: float
    permutation_importance: float | None = Field(
        description="None where a held-out class holds fewer than five samples"
    )


class BiomarkerResult(BaseModel):
    transformation: str
    batch_correction: str | None = Field(
        default=None,
        description="How a batch shift was removed, where it was, and where it was estimated",
    )
    gene_aggregation: GeneAggregation | None = Field(
        default=None, description="Set when the features were collapsed onto genes"
    )
    quality: QualityReport
    differential: DifferentialResult
    correlation: CorrelationResult
    pca: PcaResult
    expression_block: ExpressionBlock | None = Field(
        default=None, description="None when no feature was selected, so there is nothing to draw"
    )
    split: SplitSummary
    baseline: ClassificationMetrics = Field(description="Predicts the training prevalence")
    models: list[ModelResult]
    primary_model: ModelName = Field(description="Best cross-validated AUROC on training data")
    candidates: list[Candidate]
    warnings: list[str]
    limitations: list[str]


class ExternalValidationResult(BaseModel):
    model_id: UUID
    model_name: str
    training_dataset: str
    transformation: str
    internal_auroc: float
    at_matched_prevalence: ClassificationMetrics | None = Field(
        default=None,
        description=(
            "The same scores decided at a threshold taken from this cohort's own score "
            "distribution, set so that the share called positive matches the training cohort's"
        ),
    )
    gene_aggregation: GeneAggregation | None = None
    score_matching: ScoreMatching | None = Field(
        default=None,
        description=(
            "Set when the model carries a reference distribution: what its probabilities become "
            "when mapped onto the scores it gave unseen training samples"
        ),
    )
    external: ClassificationMetrics
    labels_read_as: str = Field(
        default="",
        description="The column and values the label was read from in this cohort",
    )
    values_matched: bool = Field(
        default=False,
        description="Every sample's values were mapped onto the training cohort's distribution",
    )
    shared_subjects: int = Field(
        default=0,
        description=(
            "Subjects of this cohort that the model was fitted on. Known only where both cohorts "
            "name their subjects"
        ),
    )
    subgroups: list[SubgroupMetrics] = []
    absent_unselected_features: int
    absent_selected_features: list[str] = Field(
        default=[], description="Features the model selected that this cohort does not carry"
    )
    shifted_features: list[str]
    warnings: list[str]
    limitations: list[str]
