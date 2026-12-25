from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from nexus.engines.base import EngineConfig

Task = Literal["regression", "classification"]
# A result is stored as JSON in one column, so the per-compound rows are capped. Above this a
# figure is a cloud anyway, and the run's own tables hold the rest.
PREDICTION_ROWS = 5000
Estimator = Literal["random_forest", "linear"]


class ActivityConfig(EngineConfig):
    activity_column: str = Field(
        description="Column of the compound table holding the measured or simulated activity"
    )
    task: Task = Field(
        default="regression",
        description="Predict the activity itself, or whether a compound is active",
    )
    active_above: float | None = Field(
        default=None,
        description="For classification: the activity above which a compound counts as active",
    )
    estimator: Estimator = Field(default="random_forest", description="Model to fit")
    use_fingerprints: bool = Field(
        default=True, description="Describe each compound by its Morgan fingerprint"
    )
    use_descriptors: bool = Field(
        default=True, description="Describe each compound by its calculated properties as well"
    )
    cv_folds: int = Field(
        default=5,
        ge=2,
        le=10,
        description="Folds of the cross-validation; the folds are split by scaffold, so a series "
        "is never on both sides of a split",
    )
    trees: int = Field(default=300, ge=10, le=2000, description="Trees in the forest")
    shuffled_repeats: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Times to repeat the whole evaluation with the labels shuffled",
    )
    matched_pairs: bool = Field(
        default=True,
        description=(
            "Find compounds differing by one substituent and report what that substitution did "
            "to the measured activity. Regression only: a difference between two classes says "
            "nothing"
        ),
    )
    minimum_pairs: int = Field(
        default=3,
        ge=2,
        le=100,
        description="Pairs a substitution needs before its average change is reported",
    )
    cliff_above: float = Field(
        default=1.0,
        gt=0,
        description=(
            "A single substitution that moves the activity by more than this is reported as an "
            "activity cliff, in the units of the activity column"
        ),
    )
    inside_domain_above: float = Field(
        default=0.4,
        gt=0,
        le=1,
        description=(
            "Tanimoto similarity to the nearest training compound at or above which a prediction "
            "counts as inside the model's applicability domain"
        ),
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=2**32 - 1,
        description="Seed for the folds, the shuffles and the model; same seed, same answer",
    )

    @model_validator(mode="after")
    def _threshold_for_classification(self) -> "ActivityConfig":
        if self.task == "classification" and self.active_above is None:
            raise ValueError(
                "classification needs active_above, the activity that counts as active"
            )
        if not self.use_fingerprints and not self.use_descriptors:
            raise ValueError("Use fingerprints, descriptors or both")
        return self


class ActivityValidationConfig(EngineConfig):
    model_id: UUID = Field(description="The finished run whose model is to be tried on this data")
    activity_column: str | None = Field(
        default=None,
        description="Column holding the activity here, when it is named differently from training",
    )


class ActivityValidationResult(BaseModel):
    model_id: UUID
    model_name: str
    training_dataset: str
    task: Task
    metric: str
    internal_score: float
    external_score: float
    compound_count: int
    scaffold_count: int
    shared_scaffolds: int = Field(
        description="Scaffolds this set shares with the training set, which weaken the test"
    )
    domain: "DomainSummary"
    extra_metrics: dict[str, float]
    predictions: list["PredictionPoint"] = Field(
        default_factory=list,
        description="Prediction per compound of the independent set, capped at PREDICTION_ROWS",
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]


class FoldScore(BaseModel):
    fold: int
    train_compounds: int
    test_compounds: int
    test_scaffolds: int
    score: float | None = Field(
        description="R-squared for regression, AUROC for classification. None where the fold's "
        "held-out compounds were all one class, which gives no AUROC"
    )
    error: float | None = Field(
        default=None, description="Root mean squared error, regression only"
    )


class Performance(BaseModel):
    metric: str
    mean: float = Field(
        description="The metric averaged over the folds that could be scored, which is every fold "
        "unless folds_unscorable says otherwise"
    )
    lowest: float
    highest: float
    folds_scored: int = Field(
        default=0,
        description="Folds the metric could be taken from; 0 in results written before "
        "this field existed",
    )
    folds_unscorable: int = Field(
        default=0,
        description="Folds whose held-out compounds were all one class, which gives no AUROC. "
        "Regression folds are always scorable, so this is 0 for them",
    )
    baseline: float = Field(description="The same metric for a model with no features")
    shuffled_mean: float | None = Field(
        default=None, description="The same metric with the labels shuffled, averaged over repeats"
    )
    shuffled_lowest: float | None = Field(
        default=None, description="The lowest of the shuffled-label repeats"
    )
    shuffled_highest: float | None = Field(
        default=None,
        description="The highest of the shuffled-label repeats, which is what beats_shuffled is "
        "measured against. Where the repeats span more than the margin they are compared by, the "
        "verdict rests on which shuffle happened to land highest",
    )
    beats_baseline: bool = Field(
        default=False, description="Scores clearly above a model that uses no features at all"
    )
    beats_shuffled: bool | None = Field(
        default=None, description="Scores clearly above every shuffled-label repeat"
    )

    @property
    def found_signal(self) -> bool:
        """Needs both: a negative score can still beat a worse shuffled one."""
        return self.beats_baseline and bool(self.beats_shuffled)


class DomainSummary(BaseModel):
    threshold: float
    median_similarity: float | None = Field(
        description="None where the model carries no training structures to measure against"
    )
    lowest_similarity: float | None = Field(description="None for the same reason")
    inside_count: int
    outside_count: int
    inside_score: float | None = Field(
        default=None, description="The metric over held-out compounds inside the domain"
    )
    outside_score: float | None = Field(
        default=None, description="The metric over held-out compounds outside it"
    )


class PredictionPoint(BaseModel):
    """One out-of-fold prediction, and how close the compound was to its training fold."""

    compound_id: str
    measured: float
    predicted: float
    nearest_similarity: float | None = Field(
        description="None where there was nothing to measure the distance against"
    )
    inside_domain: bool | None = Field(
        description="The nearest training compound is at least inside_domain_above similar to "
        "this one. It says the model has seen chemistry like this, not that the prediction is "
        "right. None where the similarity is not known"
    )


class FeatureImportance(BaseModel):
    name: str
    importance: float


class SubstitutionEffect(BaseModel):
    from_group: str
    to_group: str
    pairs: int
    cores: int = Field(description="Distinct cores the substitution was made on")
    mean_change: float = Field(description="Mean change in the activity, in its own units")
    sd_change: float
    largest_change: float
    same_direction: int = Field(
        default=0, description="Pairs that moved the way the mean did; the rest moved against it"
    )
    consistent: bool = Field(
        description="The mean change is larger than the spread around it. Not the same as every "
        "pair agreeing in direction, which same_direction counts. Read it against the pair count: "
        "on shuffled activity this was true of 31% of three-pair substitutions and none of 25 "
        "with ten pairs or more"
    )


class ActivityCliff(BaseModel):
    first: str
    second: str
    from_group: str
    to_group: str
    first_activity: float
    second_activity: float
    change: float


class MatchedPairs(BaseModel):
    compared: int = Field(description="Pairs found, before any grouping")
    cores: int = Field(description="Distinct cores those pairs were built on")
    substitutions: list[SubstitutionEffect] = Field(
        description="Substitutions seen on enough pairs to summarise, up to a cap"
    )
    substitutions_found: int = Field(
        default=0, description="Substitutions summarised, before the reporting cap"
    )
    cliffs: list[ActivityCliff] = Field(
        description="The pairs that move the activity most on one substitution, up to a cap"
    )
    cliffs_found: int = Field(default=0, description="Cliffs found, before the reporting cap")
    cliff_above: float


class ActivityResult(BaseModel):
    compound_count: int
    scaffold_count: int
    task: Task
    activity_column: str
    active_fraction: float | None = Field(
        default=None, description="Share of compounds counted as active, classification only"
    )
    feature_count: int
    folds: list[FoldScore]
    performance: Performance
    extra_metrics: dict[str, float] = Field(
        default_factory=dict, description="Metrics computed over the pooled held-out predictions"
    )
    domain: DomainSummary
    matched_pairs: MatchedPairs | None = Field(
        default=None,
        description=(
            "What a single substitution did to the measured activity, which is evidence from "
            "the data rather than anything the model concluded"
        ),
    )
    top_features: list[FeatureImportance]
    predictions: list[PredictionPoint] = Field(
        default_factory=list,
        description="Out-of-fold prediction per compound, capped at PREDICTION_ROWS",
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
