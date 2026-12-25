"""The biomarker engine must find effects that exist and none that do not."""

import csv
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from nexus.core.errors import InvalidInputError
from nexus.datasets.expression import ExpressionData
from nexus.datasets.manifest import FileRole, ManifestFile, MetadataColumns, ValueScale
from nexus.datasets.synthetic import (
    MATRIX_NAME,
    METADATA_NAME,
    SyntheticConfig,
    SyntheticDataset,
    generate,
)
from nexus.engines.base import EngineInputs
from nexus.engines.biomarkers.batch import fit_batch_correction
from nexus.engines.biomarkers.evaluation import (
    LeakageError,
    assert_no_leakage,
    bootstrap_auroc,
    classification_metrics,
    fast_auroc,
    grouped_folds,
    held_out_split,
    subgroup_metrics,
)
from nexus.engines.biomarkers.external import ExternalValidationEngine
from nexus.engines.biomarkers.modelling import _fit, selected_names
from nexus.engines.biomarkers.preprocessing import (
    AnalysisData,
    match_distribution,
    prepare,
    to_log2,
)
from nexus.engines.biomarkers.quality import assess_quality, cramers_v, robust_outliers
from nexus.engines.biomarkers.schemas import (
    BiomarkerConfig,
    BiomarkerResult,
    ExternalValidationConfig,
    ExternalValidationResult,
)
from nexus.engines.biomarkers.statistics import (
    adjusted_table,
    differential_analysis,
    principal_components,
    strongest_correlations,
    welch_table,
)
from nexus.engines.biomarkers.training import BiomarkerDiscoveryEngine

pytestmark = pytest.mark.scientific

COLUMNS = MetadataColumns(sample_id="sample_id", subject_id="subject_id", batch="batch")
InputsFactory = Callable[[SyntheticDataset], EngineInputs]


def analysis_data(dataset: SyntheticDataset) -> AnalysisData:
    values = ExpressionData(dataset.counts.astype(float), dataset.metadata)
    return prepare(values, COLUMNS, ValueScale.COUNTS, "condition", "case", "control")


def test_preparing_a_contrast_with_one_class_named_twice_is_refused() -> None:
    """The backstop under the engines, which each refuse this earlier in their own words."""
    dataset = generate(SyntheticConfig(subjects=20, features=20, informative_features=0))
    values = ExpressionData(dataset.counts.astype(float), dataset.metadata)
    with pytest.raises(InvalidInputError, match="only one side"):
        prepare(values, COLUMNS, ValueScale.COUNTS, "condition", "case", "case")


def config(**changes: Any) -> BiomarkerConfig:
    defaults = {"label_column": "condition", "positive_class": "case",
                "negative_class": "control", "models": ["logistic_regression"],
                "bootstrap_samples": 200}  # fmt: skip
    return BiomarkerConfig(**(defaults | changes))


def discover(inputs: EngineInputs, **changes: Any) -> BiomarkerResult:
    result = BiomarkerDiscoveryEngine().run(config(**changes), inputs).result
    assert isinstance(result, BiomarkerResult)
    return result


@pytest.fixture(scope="module")
def strong() -> SyntheticDataset:
    return generate(SyntheticConfig(log2_fold_change=1.5, features=300))


# Synthetic data


def test_generator_is_deterministic_and_cohorts_share_biology() -> None:
    first, again = generate(SyntheticConfig()), generate(SyntheticConfig())
    pd.testing.assert_frame_equal(first.counts, again.counts)
    other = generate(SyntheticConfig(cohort_seed=2))
    assert other.true_effects == first.true_effects
    assert not set(other.counts.index) & set(first.counts.index)
    assert not np.array_equal(other.counts, first.counts)


# Statistics


def test_welch_matches_scipy_with_missing_values() -> None:
    generator = np.random.default_rng(0)
    a = pd.DataFrame(generator.normal(0.5, 1, (12, 6)))
    b = pd.DataFrame(generator.normal(0, 2, (9, 6)))
    a.iloc[0, 1] = b.iloc[3, 1] = np.nan
    table = welch_table(a, b)
    for column in range(6):
        x, y = a[column].dropna(), b[column].dropna()
        expected = stats.ttest_ind(x, y, equal_var=False)
        interval = expected.confidence_interval(0.95)
        assert table["p_value"][column] == pytest.approx(expected.pvalue)
        assert table["ci_low"][column] == pytest.approx(interval.low)
        assert table["ci_high"][column] == pytest.approx(interval.high)
    # Published correction factor: J = 1 - 3 / (4 * df - 1), here with df = 19.
    pooled = np.sqrt((11 * a[0].var() + 8 * b[0].var()) / 19)
    cohens_d = (a[0].mean() - b[0].mean()) / pooled
    assert table["hedges_g"][0] == pytest.approx(cohens_d * (1 - 3 / (4 * 19 - 1)))


def test_untestable_features_are_not_reported_as_significant() -> None:
    constant = pd.DataFrame({"constant": [1.0, 1, 1], "sparse": [1.0, np.nan, np.nan]})
    other = pd.DataFrame({"constant": [2.0, 2, 2], "sparse": [1.0, 2, 3]})
    assert welch_table(constant, other)[["p_value", "q_value"]].isna().all(axis=None)


def test_differential_analysis_recovers_known_effects(strong: SyntheticDataset) -> None:
    result = differential_analysis(analysis_data(strong), 0.05)
    found = {
        row.feature_id: row
        for row in result.features
        if row.q_value is not None and row.q_value <= 0.05
    }
    truth = strong.true_effects
    assert len(found.keys() & truth.keys()) >= 0.9 * len(truth)
    false_discoveries = len(found.keys() - truth.keys())
    assert false_discoveries <= 0.2 * len(found)
    for name in found.keys() & truth.keys():
        assert np.sign(found[name].log2_fold_change or 0) == np.sign(truth[name])


def test_false_discoveries_are_controlled_when_nothing_differs() -> None:
    """With no true effect, at most about 5% of cohorts should show any discovery."""
    cohorts_with_findings = 0
    for seed in range(40):
        null = generate(SyntheticConfig(informative_features=0, features=100, cohort_seed=seed))
        result = differential_analysis(analysis_data(null), 0.05)
        cohorts_with_findings += result.significant_features > 0
    # P(more than 7 of 40) is below 0.1% if the rate is 5%.
    assert cohorts_with_findings <= 7


def test_linear_model_without_covariates_is_students_t_test() -> None:
    generator = np.random.default_rng(0)
    values = pd.DataFrame(generator.normal(size=(20, 4)))
    values.iloc[0, 1] = np.nan
    label = pd.Series([0.0, 1.0] * 10)
    table = adjusted_table(values, pd.DataFrame({"intercept": 1.0, "label": label}))
    for column in range(4):
        x = values[column][label == 1].dropna()
        y = values[column][label == 0].dropna()
        expected = stats.ttest_ind(x, y)
        assert table["p_value"][column] == pytest.approx(expected.pvalue)
        assert table["ci_low"][column] == pytest.approx(expected.confidence_interval().low)


def test_linear_model_matches_partial_regression() -> None:
    """By the Frisch-Waugh theorem, regressing residuals on residuals gives the same effect."""
    generator = np.random.default_rng(1)
    age = generator.normal(size=40)
    label = (age + generator.normal(size=40) > 0).astype(float)
    values = pd.DataFrame({"g": 2 * age + 0.5 * label + generator.normal(size=40)})
    design = pd.DataFrame({"intercept": 1.0, "label": label, "age": age})
    nuisance = np.column_stack([np.ones(40), age])

    def residuals(target: Any) -> Any:
        return target - nuisance @ np.linalg.lstsq(nuisance, target)[0]

    y, x = residuals(values["g"].to_numpy()), residuals(label)
    effect = (x @ y) / (x @ x)
    error = np.sqrt(((y - effect * x) ** 2).sum() / 37 / (x @ x))
    table = adjusted_table(values, design)
    assert table["log2_fold_change"]["g"] == pytest.approx(effect)
    assert table["p_value"]["g"] == pytest.approx(2 * stats.t.sf(abs(effect / error), 37))


def test_the_quality_block_counts_the_samples_in_each_batch_and_group() -> None:
    """The figure of the design rests on these counts, so they are checked against the cohort."""
    data = generate(SyntheticConfig(features=50, subjects=60, batches=3, batch_confounding=0.9))
    report = assess_quality(analysis_data(data), "case", "control")
    counted = {(item.batch, item.group): item.samples for item in report.group_batch_counts}
    by_hand = data.metadata.groupby(["batch", "condition"]).size().to_dict()
    assert counted == {key: int(value) for key, value in by_hand.items()}
    assert sum(counted.values()) == len(data.metadata)
    assert report.batch_label_association is not None
    assert report.batch_label_association > 0.5, "the cohort was built confounded"


def test_adjustment_removes_false_findings_caused_by_batch() -> None:
    settings = SyntheticConfig(
        informative_features=0, features=200, batch_confounding=0.6, batch_effect_sd=1
    )
    false_unadjusted, false_adjusted = [], []
    for seed in range(8):
        data = analysis_data(generate(settings.model_copy(update={"cohort_seed": seed})))
        false_unadjusted.append(differential_analysis(data, 0.05).significant_features)
        adjusted = differential_analysis(data, 0.05, ["batch"])
        false_adjusted.append(adjusted.significant_features)
    assert np.mean(false_unadjusted) > 20
    assert np.mean(false_adjusted) < 1


def test_adjustment_keeps_real_effects() -> None:
    dataset = generate(
        SyntheticConfig(log2_fold_change=1.5, batch_confounding=0.5, batch_effect_sd=1)
    )
    result = differential_analysis(analysis_data(dataset), 0.05, ["batch"])
    assert result.adjusted_for == ["batch"]
    found = {r.feature_id for r in result.features if r.q_value is not None and r.q_value <= 0.05}
    assert len(found & dataset.true_effects.keys()) >= 0.8 * len(dataset.true_effects)
    assert len(found - dataset.true_effects.keys()) <= 0.2 * len(found)


def test_impossible_adjustments_are_refused() -> None:
    confounded = generate(SyntheticConfig(batch_confounding=1, features=20))
    with pytest.raises(InvalidInputError, match="cannot be separated"):
        differential_analysis(analysis_data(confounded), 0.05, ["batch"])
    repeated = generate(SyntheticConfig(subjects=20, samples_per_subject=2, features=20))
    metadata = repeated.metadata.assign(day=["1", "2"] * 20)
    data = analysis_data(replace(repeated, metadata=metadata))
    with pytest.raises(InvalidInputError, match="repeated samples"):
        differential_analysis(data, 0.05, ["day"])
    with pytest.raises(InvalidInputError, match="not numeric"):
        differential_analysis(data, 0.05, [], ["batch"])
    with pytest.raises(InvalidInputError, match="too few subjects"):
        differential_analysis(data, 0.05, ["subject_id"])


def test_repeated_samples_do_not_inflate_the_sample_size() -> None:
    data = analysis_data(generate(SyntheticConfig(subjects=20, samples_per_subject=3)))
    result = differential_analysis(data, 0.05)
    assert (result.positive_units, result.negative_units) == (10, 10)
    assert any("averaged" in text for text in result.assumptions)


def test_correlation_and_pca_find_planted_structure() -> None:
    generator = np.random.default_rng(0)
    values = pd.DataFrame(generator.normal(size=(50, 6)), columns=list("abcdef"))
    values["b"] = -values["a"] + generator.normal(0, 0.01, 50)
    pair = strongest_correlations(values).strongest_pairs[0]
    assert {pair.feature_a, pair.feature_b} == {"a", "b"}
    assert pair.pearson_r < -0.99
    values["constant"] = 1.0
    pca = principal_components(values, seed=0)
    assert np.shape(pca.coordinates) == (50, 5)
    assert pca.explained_variance_ratio[0] > 1 / 6


# Preprocessing and quality control


def test_normalisation_removes_sequencing_depth() -> None:
    counts = pd.DataFrame([[10.0, 30, 60], [100, 300, 600]])
    log2, _ = to_log2(counts, ValueScale.COUNTS)
    np.testing.assert_allclose(log2.iloc[0], log2.iloc[1])
    with pytest.raises(InvalidInputError, match="no counts"):
        to_log2(counts * 0, ValueScale.COUNTS)


def test_quality_report_flags_planted_problems() -> None:
    dataset = generate(SyntheticConfig(subjects=40, features=50, informative_features=0))
    counts, metadata = dataset.counts.copy(), dataset.metadata.copy()
    counts.iloc[:, 0] = 0
    counts.iloc[1] = counts.iloc[0]
    metadata["batch"] = np.where(metadata["condition"] == "case", "B1", "B2")
    metadata.loc[metadata.index[-1], "condition"] = "unknown"
    data = analysis_data(replace(dataset, counts=counts, metadata=metadata))
    report = assess_quality(data, "case", "control")
    codes = {issue.code for issue in report.issues}
    expected = {"zero_variance", "duplicate_profiles", "batch_confounding", "excluded_samples"}
    assert expected <= codes
    assert report.batch_label_association == pytest.approx(1)
    assert report.duplicate_profile_samples == list(counts.index[:2])


def test_the_outlier_flag_is_quiet_on_cohorts_where_nothing_is_odd() -> None:
    """The rule is published (modified z-score over 3.5) but had never been run against a cohort
    with nothing planted. Measured over 12 cohorts a row: 0 of 240 samples flagged at 20 samples,
    0 of 720 at 60, 3 of 2,400 at 200. A sample shifted by half a log2 unit is found in 10 of 12,
    by a whole unit in 12 of 12.
    """
    flagged = 0
    found = 0
    for seed in range(1, 7):
        data = analysis_data(
            generate(
                SyntheticConfig(subjects=60, features=500, informative_features=0, cohort_seed=seed)
            )
        )
        medians = data.log2.median(axis=1)
        flagged += int(robust_outliers(medians).sum())
        shifted = data.log2.copy()
        shifted.iloc[0] = shifted.iloc[0] + 1.0
        found += int(bool(robust_outliers(shifted.median(axis=1)).iloc[0]))
    assert flagged == 0
    assert found == 6


def test_outliers_and_association_helpers() -> None:
    values = pd.Series([1.0, 1.1, 0.9, 1.05, 0.95, 9])
    assert robust_outliers(values).tolist() == [False] * 5 + [True]
    assert not robust_outliers(pd.Series([1.0, 1, 1, 5])).any()
    assert cramers_v(pd.Series(list("aabb")), pd.Series(list("xyxy"))) == pytest.approx(0)
    assert cramers_v(pd.Series(list("aaaa")), pd.Series(list("xyxy"))) is None


# Leakage


def test_subjects_are_never_divided_between_folds() -> None:
    data = analysis_data(generate(SyntheticConfig(subjects=40, samples_per_subject=4)))
    for train, test in grouped_folds(data, 5, seed=0):
        assert not set(data.subjects.iloc[train]) & set(data.subjects.iloc[test])


def test_deliberate_leakage_is_detected() -> None:
    data = analysis_data(generate(SyntheticConfig(subjects=10, samples_per_subject=2)))
    everything = np.arange(20)
    with pytest.raises(LeakageError, match="sample"):
        assert_no_leakage(data, everything, everything[:2])
    with pytest.raises(LeakageError, match="subject"):
        assert_no_leakage(data, everything[::2], everything[1::2])


def test_copied_profiles_under_new_names_are_detected() -> None:
    dataset = generate(SyntheticConfig(subjects=40, features=50))
    copies, metadata = dataset.counts.copy(), dataset.metadata.copy()
    copies.index = copies.index + "-copy"
    metadata.index = copies.index
    metadata["subject_id"] += "-copy"
    leaked = replace(
        dataset,
        counts=pd.concat([dataset.counts, copies]),
        metadata=pd.concat([dataset.metadata, metadata]),
    )
    with pytest.raises(LeakageError, match="Identical expression profiles"):
        held_out_split(analysis_data(leaked), 0.25, seed=0)


def test_feature_selection_ignores_held_out_samples(strong: SyntheticDataset) -> None:
    """Changing only the test samples must not change what the model selects or learns."""
    data = analysis_data(strong)
    train, test = held_out_split(data, 0.25, seed=0)
    altered = data.log2.copy()
    altered.iloc[test] = np.random.default_rng(0).normal(100, 50, (len(test), altered.shape[1]))
    models = [
        _fit("logistic_regression", config(), 1, values.iloc[train], data.labels.iloc[train])
        for values in (data.log2, altered)
    ]
    assert selected_names(models[0]) == selected_names(models[1])
    np.testing.assert_array_equal(models[0][-1].coef_, models[1][-1].coef_)


def test_random_labels_give_chance_performance(engine_inputs: InputsFactory) -> None:
    """Selecting features before splitting would push this average far above 0.5."""
    scores = []
    for seed in range(12):
        null = generate(
            SyntheticConfig(informative_features=0, subjects=60, features=1000, cohort_seed=seed)
        )
        result = discover(engine_inputs(null), bootstrap_samples=100, permutation_repeats=5)
        scores.append(result.models[0].cross_validation.auroc_mean)
    assert np.mean(scores) == pytest.approx(0.5, abs=0.08)


# Evaluation


def test_metrics_match_a_worked_example() -> None:
    labels = pd.Series([1, 1, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.6, 0.4, 0.2, 0.1, 0.05])
    result = classification_metrics(labels, scores, pd.Series(range(8)), 200, 0)
    matrix = result.confusion_matrix
    assert (matrix.true_positive, matrix.false_positive) == (2, 1)
    assert (matrix.true_negative, matrix.false_negative) == (4, 1)
    assert result.accuracy == 0.75
    assert result.precision == result.recall == result.f1 == pytest.approx(2 / 3)
    assert result.specificity == 0.8
    assert result.auroc == pytest.approx(13 / 15)
    assert result.calibration == []


def test_precision_is_undefined_without_positive_predictions() -> None:
    labels = pd.Series([1, 0, 0])
    result = classification_metrics(labels, np.full(3, 0.1), pd.Series(range(3)), 100, 0)
    assert result.precision is None
    assert (result.recall, result.f1, result.auroc) == (0, 0, 0.5)


def test_subgroup_metrics_by_hand() -> None:
    labels = pd.Series([1] * 5 + [0] * 5 + [1, 1])
    scores = np.array([0.9] * 4 + [0.2] + [0.1] * 4 + [0.8] + [0.9, 0.1])
    metadata = pd.DataFrame({"site": ["A"] * 10 + ["B"] * 2})
    first, second = subgroup_metrics(labels, scores, metadata, ["site"])
    assert (first.value, first.sample_count, first.positive_count) == ("A", 10, 5)
    assert (first.recall, first.specificity, first.accuracy) == (0.8, 0.8, 0.8)
    assert first.auroc == pytest.approx(roc_auc_score(labels[:10], scores[:10]))
    assert (second.recall, second.specificity, second.auroc) == (0.5, None, None)


def test_fast_auroc_equals_scikit_learn_including_ties() -> None:
    generator = np.random.default_rng(0)
    for _ in range(20):
        labels = np.r_[0, 1, generator.integers(0, 2, 30)]
        scores = generator.integers(0, 8, 32) / 8
        assert fast_auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_bootstrap_resamples_subjects_not_samples() -> None:
    generator = np.random.default_rng(0)
    labels = np.repeat(np.arange(30) % 2, 10)
    scores = np.repeat(generator.normal(np.arange(30) % 2, 1), 10)
    subjects = np.repeat(np.arange(30), 10).astype(object)
    clustered = bootstrap_auroc(labels, scores, subjects, 500, 0)
    naive = bootstrap_auroc(labels, scores, np.arange(300).astype(object), 500, 0)
    assert clustered is not None
    assert naive is not None
    # Ten copies of each subject add no information, so the interval must stay wide.
    assert clustered.high - clustered.low > 2 * (naive.high - naive.low)


def test_no_interval_is_claimed_for_perfect_or_constant_scores() -> None:
    labels, subjects = np.repeat([0, 1], 10), np.arange(20).astype(object)
    assert bootstrap_auroc(labels, labels.astype(float), subjects, 100, 0) is None
    assert bootstrap_auroc(labels, np.full(20, 0.5), subjects, 100, 0) is None


# Complete runs


def test_run_recovers_signal_with_every_model(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    result = discover(
        engine_inputs(strong),
        models=["logistic_regression", "random_forest", "gradient_boosting"],
        forest_trees=50,
    )
    for model in result.models:
        assert model.held_out.auroc > 0.9
        assert model.held_out.brier_score < result.baseline.brier_score
    best = max(result.models, key=lambda model: model.cross_validation.auroc_mean)
    assert result.primary_model == best.name
    always_selected = {c.feature_id for c in result.candidates if c.selection_frequency == 1}
    assert len(always_selected & strong.true_effects.keys()) >= 0.8 * len(always_selected)
    assert not set(result.split.training_samples) & set(result.split.test_samples)


def test_runs_are_reproducible_and_seeds_matter(engine_inputs: InputsFactory) -> None:
    inputs = engine_inputs(generate(SyntheticConfig(features=60)))
    options = {"models": ["random_forest"], "forest_trees": 20}
    assert discover(inputs, **options) == discover(inputs, **options)
    parallel = replace(inputs, n_jobs=2)
    assert discover(parallel, **options) == discover(inputs, **options)
    assert discover(inputs, seed=1, **options) != discover(inputs, **options)


def test_more_features_requested_than_available(engine_inputs: InputsFactory) -> None:
    inputs = engine_inputs(generate(SyntheticConfig(features=10, informative_features=2)))
    assert len(discover(inputs, selected_features=1000).candidates) == 10


def test_missing_values_are_handled(engine_inputs: InputsFactory) -> None:
    dataset = generate(SyntheticConfig(features=40, informative_features=5, log2_fold_change=2))
    holes = np.random.default_rng(0).random(dataset.counts.shape) < 0.1
    counts = dataset.counts.astype("Int64").mask(holes)
    counts.iloc[:, 0] = pd.NA
    result = discover(engine_inputs(replace(dataset, counts=counts)))
    assert result.quality.missing_fraction == pytest.approx(0.12, abs=0.02)
    assert result.models[0].held_out.auroc > 0.8


@pytest.mark.parametrize(
    ("subjects", "changes", "message"),
    [
        (8, {"cv_folds": 5}, "needs at least"),
        (40, {"label_column": "absent"}, "not in the metadata"),
        (40, {"label_column": "batch"}, "cannot also be"),
        (40, {"positive_class": "absent"}, "No sample has the label"),
        (40, {"subgroup_columns": ["absent"]}, "not in the metadata"),
    ],
)
def test_unsuitable_requests_are_explained(
    engine_inputs: InputsFactory, subjects: int, changes: dict[str, Any], message: str
) -> None:
    dataset = generate(SyntheticConfig(subjects=subjects, features=20, informative_features=0))
    with pytest.raises(InvalidInputError, match=message):
        discover(engine_inputs(dataset), **changes)


# External validation


def validate(
    training: SyntheticDataset, external: SyntheticDataset, engine_inputs: InputsFactory
) -> ExternalValidationResult:
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(training)).models[0]
    settings = ExternalValidationConfig(
        model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
    )
    inputs = replace(engine_inputs(external), model=model)
    result = ExternalValidationEngine().run(settings, inputs).result
    assert isinstance(result, ExternalValidationResult)
    return result


def test_external_validation_separates_real_from_absent_signal(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    shared = SyntheticConfig(
        dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300
    )
    good = validate(strong, generate(shared), engine_inputs)
    assert good.external.auroc > 0.9
    no_effect = shared.model_copy(update={"log2_fold_change": 0.0})
    bad = validate(strong, generate(no_effect), engine_inputs)
    assert bad.external.auroc < 0.7
    assert any("lower" in warning for warning in bad.warnings)


def validated(
    training: SyntheticDataset,
    external: SyntheticDataset,
    engine_inputs: InputsFactory,
    **changes: Any,
) -> ExternalValidationResult:
    """As ``validate``, but with the validation settings open to change."""
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(training)).models[0]
    settings = ExternalValidationConfig(
        model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200, **changes
    )
    inputs = replace(engine_inputs(external), model=model)
    result = ExternalValidationEngine().run(settings, inputs).result
    assert isinstance(result, ExternalValidationResult)
    return result


@pytest.mark.parametrize("changes", [{"positive_class": "control"}, {"negative_class": "case"}])
def test_naming_one_class_as_the_other_is_refused(
    strong: SyntheticDataset, engine_inputs: InputsFactory, changes: dict[str, Any]
) -> None:
    """Half the contrast given, half taken from the model, both reading the same.

    This used to put every sample on one side and die with a ZeroDivisionError inside the
    metrics, where nothing said what the caller had done.
    """
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    with pytest.raises(InvalidInputError, match="both read as"):
        validated(strong, external, engine_inputs, **changes)


def sharing_subjects(training: SyntheticDataset, external: SyntheticDataset) -> SyntheticDataset:
    """The external cohort, with its subjects renamed to the training cohort's."""
    borrowed = list(training.metadata["subject_id"])
    metadata = external.metadata.copy()
    metadata["subject_id"] = [borrowed[index % len(borrowed)] for index in range(len(metadata))]
    return replace(external, metadata=metadata)


def test_a_cohort_of_the_same_people_is_refused_as_external_validation(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """The point of an external cohort is other people, and GEO studies really do share them."""
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    with pytest.raises(InvalidInputError, match="not an independent evaluation"):
        validate(strong, sharing_subjects(strong, external), engine_inputs)


def test_shared_subjects_are_counted_and_warned_about_when_they_are_allowed(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = sharing_subjects(
        strong, generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    )
    result = validated(strong, external, engine_inputs, allow_shared_subjects=True)
    assert result.shared_subjects > 0
    assert any("remembers those people" in warning for warning in result.warnings)


def test_an_independent_cohort_reports_no_shared_subjects(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    result = validate(strong, external, engine_inputs)
    assert result.shared_subjects == 0
    assert not any("remembers" in warning for warning in result.warnings)


def test_the_training_subjects_are_recorded_as_digests_not_as_identifiers(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(strong)).models[0]
    recorded = model.context["training_subjects"]
    assert recorded
    assert all(len(digest) == 64 for digest in recorded)
    identifiers = set(strong.metadata["subject_id"])
    assert not identifiers & set(recorded)
    # Only the training part of the cohort, not every subject in it.
    assert len(recorded) < len(identifiers)


def _selected_by_a_model(training: SyntheticDataset, engine_inputs: InputsFactory) -> list[str]:
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(training)).models[0]
    return list(model.context["selected_features"])


def test_features_the_cohort_lacks_are_filled_and_said_to_be(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """Allowed, because a cohort measured on another platform is the usual case, but the run has
    to say the model predicted without them."""
    selected = _selected_by_a_model(strong, engine_inputs)
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    thinned = replace(external, counts=external.counts.drop(columns=selected[:2]))
    result = validated(strong, thinned, engine_inputs, allow_missing_features=True)
    assert result.absent_selected_features == sorted(selected[:2])
    assert any(
        f"2 of the {len(selected)} features the model selected are not in this cohort" in warning
        for warning in result.warnings
    )


def test_a_cohort_whose_values_sit_elsewhere_is_called_shifted(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    # The model's own features multiplied by sixteen, which is four on the log2 scale. Lifting
    # every feature would be cancelled by the library-size normalisation, as it should be.
    counts = external.counts.copy()
    selected = _selected_by_a_model(strong, engine_inputs)
    counts[selected] = counts[selected] * 16
    lifted = replace(external, counts=counts)
    result = validated(strong, lifted, engine_inputs)
    assert any("suggests a cohort or batch shift" in warning for warning in result.warnings)
    # A shift of this size is also what breaks the 0.5 threshold while the ranking survives,
    # which is the other warning worth having, so it is checked where it actually happens.
    if result.external.auroc >= 0.75:
        assert result.external.balanced_accuracy < 0.6
        assert any("the calibration does not" in warning for warning in result.warnings)
        assert result.at_matched_prevalence is not None


def test_holes_in_the_cohort_are_filled_from_the_training_medians(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    selected = _selected_by_a_model(strong, engine_inputs)
    counts = external.counts.astype("Int64")
    counts.loc[counts.index[:4], selected[0]] = pd.NA
    result = validated(strong, replace(external, counts=counts), engine_inputs)
    assert any("filled with medians from the training cohort" in w for w in result.warnings)


def test_external_validation_requires_the_model_features(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=2, features=300))
    removed = replace(external, counts=external.counts.drop(columns=list(strong.true_effects)))
    with pytest.raises(InvalidInputError, match="absent"):
        validate(strong, removed, engine_inputs)


# Hyperparameter tuning


def test_tuning_chooses_inside_each_fold_and_records_what_it_chose(
    engine_inputs: InputsFactory, strong: SyntheticDataset
) -> None:
    result = discover(engine_inputs(strong), tune=True, inner_folds=2, cv_folds=3)
    model = result.models[0]
    assert model.tuning is not None
    assert model.tuning.candidates == 3
    assert len(model.tuning.chosen_by_fold) == 3, "one choice per outer fold, made without it"
    assert set(model.tuning.chosen) == {"alpha"}
    assert model.hyperparameters["alpha"] == model.tuning.chosen["alpha"]
    assert any("chosen inside each training fold" in line for line in result.limitations)


def test_tuning_does_not_inflate_performance_on_random_labels(
    engine_inputs: InputsFactory,
) -> None:
    """Choosing hyperparameters on the fold it is scored on would lift this above 0.5."""
    scores = []
    for seed in range(8):
        null = generate(
            SyntheticConfig(informative_features=0, subjects=60, features=200, cohort_seed=seed)
        )
        result = discover(
            engine_inputs(null),
            tune=True,
            inner_folds=2,
            cv_folds=3,
            bootstrap_samples=100,
            permutation_repeats=5,
        )
        scores.append(result.models[0].cross_validation.auroc_mean)
    assert np.mean(scores) == pytest.approx(0.5, abs=0.1)


def test_tuning_is_refused_when_there_are_too_few_subjects(engine_inputs: InputsFactory) -> None:
    tiny = generate(SyntheticConfig(subjects=12, features=50))
    with pytest.raises(InvalidInputError, match="subjects available"):
        discover(engine_inputs(tiny), tune=True, inner_folds=10, cv_folds=2)


# Covariates as model features


def test_models_can_condition_on_batch(engine_inputs: InputsFactory) -> None:
    """With batch given as a feature, the model sees it instead of learning it as signal."""
    confounded = generate(
        SyntheticConfig(features=200, batch_confounding=0.9, log2_fold_change=0.8)
    )
    plain = discover(engine_inputs(confounded), categorical_covariates=["batch"])
    conditioned = discover(
        engine_inputs(confounded), categorical_covariates=["batch"], model_covariates=True
    )
    assert "covariate:batch" not in str(plain.models[0].features)
    used = [item.feature_id for item in conditioned.models[0].features]
    assert any(name.startswith("covariate:batch") for name in used), used


def test_a_covariate_is_not_dropped_by_feature_selection(engine_inputs: InputsFactory) -> None:
    """Selection keeps a fixed number of expression features; covariates bypass it."""
    data = generate(SyntheticConfig(features=200))
    result = discover(
        engine_inputs(data),
        categorical_covariates=["batch"],
        model_covariates=True,
        selected_features=5,
    )
    names = [item.feature_id for item in result.models[0].features]
    assert sum(not name.startswith("covariate:") for name in names) == 5
    assert any(name.startswith("covariate:batch") for name in names)


def test_a_model_trained_with_covariates_validates_on_another_cohort(
    engine_inputs: InputsFactory,
) -> None:
    """The second cohort has its own batches, which the encoder must not choke on."""
    first = generate(SyntheticConfig(dataset_id="cohort-one", features=200, cohort_seed=1))
    second = generate(SyntheticConfig(dataset_id="cohort-two", features=200, cohort_seed=2))
    training = BiomarkerDiscoveryEngine().run(
        config(categorical_covariates=["batch"], model_covariates=True), engine_inputs(first)
    )
    model = next(item for item in training.models if item.is_primary)
    assert model.context["covariates"] == {"categorical": ["batch"], "numeric": []}
    validation = ExternalValidationEngine().run(
        ExternalValidationConfig(model_id=uuid4()),
        replace(engine_inputs(second), model=model),
    )
    result = validation.result
    assert isinstance(result, ExternalValidationResult)
    assert 0 <= result.external.auroc <= 1


def test_a_cohort_that_records_the_contrast_in_its_own_words_can_be_validated(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """Another group's cohort names the same two groups differently, which is only naming."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    renamed = external.metadata.rename(columns={"condition": "tobacco_use"})
    renamed["tobacco_use"] = renamed["tobacco_use"].map(
        {"case": "Cigarette_Smoker", "control": "Non-Tobacco_User"}
    )
    result = validated(
        strong,
        replace(external, metadata=renamed),
        engine_inputs,
        label_column="tobacco_use",
        positive_class="Cigarette_Smoker",
        negative_class="Non-Tobacco_User",
    )
    assert result.external.auroc > 0.9
    assert "tobacco_use: Cigarette_Smoker against Non-Tobacco_User" in result.labels_read_as
    assert "trained on condition: case against control" in result.labels_read_as


def test_a_cohort_using_the_training_names_says_so_plainly(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    result = validated(strong, external, engine_inputs)
    assert result.labels_read_as == "condition: case against control"


def on_platform(
    dataset: SyntheticDataset,
    prefix: str,
    tmp_path: Path,
    symbol: str = "GENE_{name}",
) -> EngineInputs:
    """The same cohort as another platform would carry it: its own probe names, the same genes."""
    counts = dataset.counts
    probes = {
        f"{prefix}_{index}_{half}": name
        for index, name in enumerate(counts.columns)
        for half in ("a", "b")
    }
    renamed = pd.DataFrame(
        {probe: counts[name] for probe, name in probes.items()}, index=counts.index
    )
    directory = tmp_path / f"{prefix}-{dataset.manifest.dataset_id}"
    directory.mkdir(parents=True, exist_ok=True)
    renamed.to_csv(directory / MATRIX_NAME, lineterminator="\n")
    dataset.metadata.to_csv(directory / METADATA_NAME, lineterminator="\n")
    with (directory / "features.csv").open("w", encoding="utf-8", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(["feature_id", "gene_symbol", "gene_id"])
        # The id belongs to the gene, so the two probes of one gene share it and so do the
        # two platforms. Only the symbol is allowed to differ between them.
        identifiers = {name: str(index) for index, name in enumerate(counts.columns)}
        rows.writerows(
            (probe, symbol.format(name=name), identifiers[name]) for probe, name in probes.items()
        )
    manifest = dataset.manifest.model_copy(
        update={
            "files": [
                *dataset.manifest.files,
                ManifestFile(name="features.csv", role=FileRole.FEATURE_ANNOTATION),
            ]
        }
    )
    return EngineInputs(
        manifest=manifest,
        files={name: directory / name for name in (MATRIX_NAME, METADATA_NAME, "features.csv")},
    )


def test_a_model_fitted_on_genes_transfers_to_another_platform(
    strong: SyntheticDataset, tmp_path: Path
) -> None:
    """Two platforms share no probe, so only a model fitted on genes can cross between them."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    training = on_platform(strong, "arrayone", tmp_path)
    validation = on_platform(external, "arraytwo", tmp_path)
    discovery = BiomarkerDiscoveryEngine().run(config(feature_space="gene_symbol"), training)
    model = discovery.models[0]
    assert isinstance(discovery.result, BiomarkerResult)
    assert discovery.result.gene_aggregation is not None
    assert discovery.result.gene_aggregation.features_per_gene_median == 2.0
    assert model.context["feature_space"] == "gene_symbol"
    assert all(name.startswith("GENE_") for name in model.context["input_features"])

    output = ExternalValidationEngine().run(
        ExternalValidationConfig(
            model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
        ),
        replace(validation, model=model),
    )
    result = output.result
    assert isinstance(result, ExternalValidationResult)
    assert result.gene_aggregation is not None
    assert result.external.auroc > 0.9


def test_a_model_fitted_on_one_platforms_features_cannot_cross(
    strong: SyntheticDataset, tmp_path: Path
) -> None:
    """Without the gene mapping the second platform shares no feature, and that is said plainly."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    model = BiomarkerDiscoveryEngine().run(config(), on_platform(strong, "arrayone", tmp_path))
    with pytest.raises(InvalidInputError, match="features used by the model are absent"):
        ExternalValidationEngine().run(
            ExternalValidationConfig(model_id="00000000-0000-0000-0000-000000000000"),
            replace(on_platform(external, "arraytwo", tmp_path), model=model.models[0]),
        )


def test_a_cohort_without_an_annotation_cannot_meet_a_gene_model(
    strong: SyntheticDataset, engine_inputs: InputsFactory, tmp_path: Path
) -> None:
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    model = (
        BiomarkerDiscoveryEngine()
        .run(config(feature_space="gene_symbol"), on_platform(strong, "arrayone", tmp_path))
        .models[0]
    )
    with pytest.raises(InvalidInputError, match="carries no feature annotation"):
        ExternalValidationEngine().run(
            ExternalValidationConfig(model_id="00000000-0000-0000-0000-000000000000"),
            replace(engine_inputs(external), model=model),
        )


def test_the_cohorts_own_threshold_changes_no_ranking(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """Moving the threshold can only change decisions, never the order the cohort was put in."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    result = validated(strong, external, engine_inputs)
    assert result.at_matched_prevalence is not None
    assert result.at_matched_prevalence.auroc == pytest.approx(result.external.auroc)
    assert result.at_matched_prevalence.auprc == pytest.approx(result.external.auprc)
    assert result.external.threshold == 0.5


def test_the_cohorts_own_threshold_invents_nothing_where_there_is_no_signal(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """Rescoring a cohort the model cannot rank must leave it at chance, not improve it."""
    no_effect = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=0.0, features=300)
    )
    result = validated(strong, no_effect, engine_inputs)
    assert result.at_matched_prevalence is not None
    assert result.at_matched_prevalence.balanced_accuracy < 0.7


def test_the_share_called_positive_matches_the_training_cohort(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(strong)).models[0]
    result = validated(strong, external, engine_inputs)
    assert result.at_matched_prevalence is not None
    matrix = result.at_matched_prevalence.confusion_matrix
    called_positive = matrix.true_positive + matrix.false_positive
    share = called_positive / result.at_matched_prevalence.sample_count
    assert share == pytest.approx(model.context["training_prevalence"], abs=0.05)


# The values behind the figures


def test_the_heatmap_block_holds_the_primary_model_features_standardised(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """A heatmap colour means nothing without a scale, so each feature is standardised."""
    result = discover(engine_inputs(strong))
    block = result.expression_block
    assert block is not None
    selected = {feature.feature_id for feature in result.models[0].features}
    assert set(block.features) == selected
    assert set(block.sample_ids) == set(result.pca.sample_ids)
    assert block.sampled_from is None
    values = np.array(block.values)
    assert values.shape == (len(block.features), len(block.sample_ids))
    # Standardised per feature, which is a row of this matrix.
    assert values.mean(axis=1) == pytest.approx(np.zeros(len(block.features)), abs=1e-9)
    assert values.std(axis=1, ddof=1) == pytest.approx(np.ones(len(block.features)), abs=1e-9)
    assert "standard deviations" in block.scale


def test_the_heatmap_block_orders_samples_so_the_groups_separate(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """With a real effect the clustering should put most cases beside other cases."""
    result = discover(engine_inputs(strong))
    block = result.expression_block
    assert block is not None
    assert len(block.groups) == len(block.sample_ids)
    assert set(block.groups) == {"case", "control"}
    changes = sum(1 for one, two in zip(block.groups, block.groups[1:], strict=False) if one != two)
    # Ordered at random, a balanced cohort changes group about half the time.
    assert changes < 0.3 * (len(block.groups) - 1)


def test_the_block_says_when_it_is_drawn_from_a_subset(
    strong: SyntheticDataset, engine_inputs: InputsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thinned picture has to say so; the analysis behind it still uses every sample."""
    monkeypatch.setattr("nexus.engines.biomarkers.statistics._BLOCK_SAMPLES", 20)
    result = discover(engine_inputs(strong))
    block = result.expression_block
    assert block is not None
    assert len(block.sample_ids) == 20
    assert block.sampled_from == len(result.pca.sample_ids)
    assert "drawn at random" in block.source
    assert result.models[0].held_out.sample_count > 20 - len(result.split.training_samples)


def test_the_projection_names_the_group_of_each_point(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    result = discover(engine_inputs(strong))
    assert len(result.pca.groups) == len(result.pca.sample_ids)
    assert set(result.pca.groups) == {"case", "control"}
    # The batch is named too, which is what makes a batch-effect figure possible.
    assert len(result.pca.batches) == len(result.pca.sample_ids)
    assert len(set(result.pca.batches)) > 1
    # The projection itself is unsupervised: naming the groups must not change the coordinates.
    unlabelled = principal_components(
        pd.DataFrame(np.array(result.pca.coordinates), index=result.pca.sample_ids), seed=0
    )
    assert unlabelled.groups == []


def test_a_wide_study_keeps_its_top_features_and_tables_the_rest() -> None:
    """A result is one JSON document, so a genome-wide table is a file, not part of it."""
    from nexus.engines.biomarkers.statistics import REPORTED_FEATURES

    wide = generate(
        SyntheticConfig(
            dataset_id="wide",
            subjects=24,
            features=REPORTED_FEATURES + 500,
            informative_features=10,
            cohort_seed=5,
        )
    )
    result = differential_analysis(analysis_data(wide), 0.05)
    assert result.tested_features == REPORTED_FEATURES + 500
    assert len(result.features) == REPORTED_FEATURES
    assert result.features_in_table_only == 500
    # The kept ones are the most significant, and the table holds every row.
    kept = [feature.p_value for feature in result.features if feature.p_value is not None]
    assert kept == sorted(kept)
    rows = result.full_table_csv.decode().strip().splitlines()
    assert len(rows) == result.tested_features + 1
    assert rows[0].split(",")[0] == "feature_id"


def test_a_model_fitted_on_entrez_ids_survives_a_renamed_symbol(
    strong: SyntheticDataset, tmp_path: Path
) -> None:
    """A gene symbol is renamed between annotation builds; its Entrez id is not."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    training = on_platform(strong, "arrayone", tmp_path)
    renamed = on_platform(external, "arraytwo", tmp_path, symbol="RENAMED_{name}")

    discovery = BiomarkerDiscoveryEngine().run(config(feature_space="entrez_gene"), training)
    model = discovery.models[0]
    assert isinstance(discovery.result, BiomarkerResult)
    assert discovery.result.gene_aggregation is not None
    assert "gene_id" in discovery.result.gene_aggregation.method
    assert model.context["feature_space"] == "entrez_gene"
    assert all(name.isdigit() for name in model.context["input_features"])

    output = ExternalValidationEngine().run(
        ExternalValidationConfig(
            model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
        ),
        replace(renamed, model=model),
    )
    result = output.result
    assert isinstance(result, ExternalValidationResult)
    assert result.external.auroc > 0.8

    # The same model fitted on symbols has nothing in common with the renamed cohort.
    by_symbol = BiomarkerDiscoveryEngine().run(config(feature_space="gene_symbol"), training)
    with pytest.raises(InvalidInputError, match="feature"):
        ExternalValidationEngine().run(
            ExternalValidationConfig(
                model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
            ),
            replace(renamed, model=by_symbol.models[0]),
        )


def test_a_batch_shift_is_estimated_with_the_class_kept_in_the_model() -> None:
    """A batch's offset must not absorb the difference between the classes."""
    generator = np.random.default_rng(0)
    rows = 40
    labels = pd.Series(np.tile([0, 1], rows // 2))
    batches = pd.Series(np.repeat(["one", "two"], rows // 2))
    base = pd.DataFrame(generator.normal(0, 0.1, (rows, 3)), columns=["a", "b", "c"])
    values = base + np.outer(labels, [2.0, 0.0, 0.0]) + np.outer(batches == "two", [3.0, 5.0, 0.0])
    correction = fit_batch_correction(values, batches, labels)
    assert correction.reference == "one"
    assert list(correction.offsets.loc["one"]) == [0.0, 0.0, 0.0]
    assert list(correction.offsets.loc["two"]) == pytest.approx([3.0, 5.0, 0.0], abs=0.1)

    corrected, untouched = correction.apply(values, batches)
    assert untouched == 0
    # The batch is gone; the class difference in the first feature is untouched.
    for name in ("a", "b", "c"):
        by_batch = corrected[name].groupby(batches.to_numpy()).mean()
        assert by_batch["one"] == pytest.approx(by_batch["two"], abs=0.2)
    difference = corrected["a"][labels == 1].mean() - corrected["a"][labels == 0].mean()
    assert difference == pytest.approx(2.0, abs=0.2)


def test_a_sample_from_an_unseen_batch_is_left_as_it_is() -> None:
    labels = pd.Series([0, 1, 0, 1])
    batches = pd.Series(["one", "one", "two", "two"])
    values = pd.DataFrame({"a": [0.0, 1.0, 4.0, 5.0]})
    correction = fit_batch_correction(values, batches, labels)
    later = pd.DataFrame({"a": [10.0, 10.0]})
    corrected, untouched = correction.apply(later, pd.Series(["two", "three"]))
    assert untouched == 1
    assert corrected["a"].to_list() == pytest.approx([6.0, 10.0])


def test_a_batch_holding_one_class_cannot_be_corrected() -> None:
    labels = pd.Series([0, 0, 1, 1])
    batches = pd.Series(["one", "one", "two", "two"])
    values = pd.DataFrame({"a": [0.0, 1.0, 4.0, 5.0]})
    with pytest.raises(InvalidInputError, match="only one class"):
        fit_batch_correction(values, batches, labels)
    with pytest.raises(InvalidInputError, match="one batch"):
        fit_batch_correction(values, pd.Series(["one"] * 4), pd.Series([0, 1, 0, 1]))


def test_removing_the_batch_shift_recovers_a_signal_the_batches_were_hiding(
    engine_inputs: InputsFactory,
) -> None:
    """Batches that shift the values by much more than the classes differ, but do not track them."""
    dataset = generate(
        SyntheticConfig(
            dataset_id="batched",
            subjects=90,
            features=200,
            log2_fold_change=0.8,
            batches=3,
            batch_confounding=0.0,
            batch_effect_sd=2.0,
        )
    )
    inputs = engine_inputs(dataset)
    plain = discover(inputs, seed=1)
    corrected = discover(inputs, seed=1, remove_batch_effect=True)
    assert corrected.models[0].held_out.auroc > plain.models[0].held_out.auroc
    assert corrected.models[0].samples_in_unseen_batches == 0
    # The correction is fitted inside the folds, so the cross-validated score moves too.
    assert (
        corrected.models[0].cross_validation.auroc_mean
        > plain.models[0].cross_validation.auroc_mean
    )


def test_a_batch_corrected_model_says_the_correction_cannot_travel(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """The offsets belong to the training cohort's batches, which a new cohort does not have."""
    model = (
        BiomarkerDiscoveryEngine()
        .run(config(remove_batch_effect=True), engine_inputs(strong))
        .models[0]
    )
    assert model.context["batch_corrected"] is True
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    output = ExternalValidationEngine().run(
        ExternalValidationConfig(
            model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
        ),
        replace(engine_inputs(external), model=model),
    )
    result = output.result
    assert isinstance(result, ExternalValidationResult)
    assert any("batch shifts taken out" in warning for warning in result.warnings)


def test_the_report_says_where_the_batch_correction_was_estimated(
    engine_inputs: InputsFactory,
) -> None:
    dataset = generate(SyntheticConfig(dataset_id="batched", features=80, batch_effect_sd=1.0))
    result = discover(engine_inputs(dataset), remove_batch_effect=True)
    assert result.batch_correction is not None
    report = BiomarkerDiscoveryEngine().render_report(
        result.model_dump(),
        dataset.manifest,
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": []},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.13.0", "platform": "linux", "packages": {}},
            "config": {"label_column": "condition"},
        },
    )
    assert "inside every training fold" in report


def as_intensities(dataset: SyntheticDataset, name: str) -> SyntheticDataset:
    """The same cohort read by another technology: a squashed, shifted intensity scale."""
    log2 = np.log2(dataset.counts.to_numpy(dtype=float) + 1.0)
    values = 4.0 + 1.7 * np.sqrt(np.maximum(log2, 0.0))
    frame = pd.DataFrame(
        values.round(3), index=dataset.counts.index, columns=dataset.counts.columns
    )
    assert dataset.manifest.measurement is not None
    measurement = dataset.manifest.measurement.model_copy(update={"value_scale": ValueScale.LOG2})
    return SyntheticDataset(
        manifest=dataset.manifest.model_copy(
            update={"dataset_id": name, "measurement": measurement}
        ),
        counts=frame,
        metadata=dataset.metadata,
        true_effects=dataset.true_effects,
    )


def test_another_technology_is_refused_until_the_values_are_matched(
    engine_inputs: InputsFactory,
) -> None:
    training = generate(SyntheticConfig(subjects=60, features=200, informative_features=10))
    external = as_intensities(
        generate(SyntheticConfig(dataset_id="external", cohort_seed=4, features=200)), "intensities"
    )
    with pytest.raises(InvalidInputError, match="match_distribution"):
        validated(training, external, engine_inputs)
    result = validated(training, external, engine_inputs, match_distribution=True)
    assert result.values_matched
    assert any("only the order" in warning for warning in result.warnings)


def test_matching_recovers_across_technologies_what_it_costs_within_one(
    engine_inputs: InputsFactory,
) -> None:
    """Replacing the numbers loses almost nothing, and is what makes the comparison possible."""
    shared = {"features": 400, "informative_features": 15, "log2_fold_change": 0.6}
    training = generate(SyntheticConfig(subjects=100, **shared))
    external = generate(SyntheticConfig(dataset_id="external", cohort_seed=4, **shared))
    plain = validated(training, external, engine_inputs).external.auroc
    matched = validated(training, external, engine_inputs, match_distribution=True).external.auroc
    other = validated(
        training, as_intensities(external, "intensities"), engine_inputs, match_distribution=True
    ).external.auroc
    assert plain > 0.7
    assert matched == pytest.approx(plain, abs=0.05)
    assert other == pytest.approx(matched, abs=0.02)


def test_matching_a_cohort_with_no_signal_still_gives_chance(
    engine_inputs: InputsFactory,
) -> None:
    """The mapping must not manufacture a result where the ranking holds none."""
    training = generate(
        SyntheticConfig(subjects=80, features=300, informative_features=15, log2_fold_change=1.5)
    )
    null = as_intensities(
        generate(
            SyntheticConfig(dataset_id="null", cohort_seed=9, features=300, log2_fold_change=0.0)
        ),
        "null-intensities",
    )
    result = validated(training, null, engine_inputs, match_distribution=True)
    assert result.external.auroc < 0.7


def test_matching_keeps_the_order_of_a_sample_s_values() -> None:
    values = pd.DataFrame([[1.0, 5.0, 3.0, 3.0], [40.0, 10.0, 20.0, 30.0]], columns=list("abcd"))
    reference = [0.0, 10.0, 20.0, 30.0]
    matched = match_distribution(values, reference)
    assert matched.iloc[0].to_list() == [0.0, 30.0, 15.0, 15.0]
    assert matched.iloc[1].to_list() == [30.0, 0.0, 10.0, 20.0]
    # Every sample now holds the same multiset of values, which is what makes two cohorts
    # comparable, and the ranking inside each sample is untouched.
    assert matched.iloc[1].rank().to_list() == values.iloc[1].rank().to_list()


RUN_PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 1, "files": []},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.13.0", "platform": "linux", "packages": {}},
    # The card reads the run's own config, which always names the two classes.
    "config": {"label_column": "condition", "positive_class": "case", "negative_class": "control"},
}


def test_the_model_card_carries_the_numbers_and_the_prohibited_uses(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """Nothing had ever rendered this card, and it is the document a reader of a model trusts."""
    result = discover(engine_inputs(strong))
    model = result.models[0]
    card = BiomarkerDiscoveryEngine().render_model_card(
        model.name, result.model_dump(), strong.manifest, RUN_PROVENANCE, []
    )
    assert model.name.replace("_", " ") in card.replace("_", " ")
    assert f"{model.held_out.auroc:.3f}" in card
    assert "Prohibited uses" in card
    assert "No external validation has been run for this model." in card


def test_the_independent_set_report_says_what_the_cohort_shares(
    strong: SyntheticDataset, engine_inputs: InputsFactory
) -> None:
    """The other report nothing had rendered."""
    external = generate(
        SyntheticConfig(dataset_id="external", cohort_seed=2, log2_fold_change=1.5, features=300)
    )
    model = BiomarkerDiscoveryEngine().run(config(), engine_inputs(strong)).models[0]
    settings = ExternalValidationConfig(
        model_id="00000000-0000-0000-0000-000000000000", bootstrap_samples=200
    )
    output = ExternalValidationEngine().run(settings, replace(engine_inputs(external), model=model))
    result = ExternalValidationResult.model_validate(output.result.model_dump())
    report = ExternalValidationEngine().render_report(
        output.result.model_dump(), external.manifest, RUN_PROVENANCE
    )
    assert f"{result.external.auroc:.3f}" in report
    assert "external" in report
    for warning in result.warnings:
        assert warning in report


def test_no_permutation_importance_from_a_handful_of_held_out_samples(
    engine_inputs: InputsFactory,
) -> None:
    # The smallest cohort the generator will make. Two samples are held out, one of each class,
    # and the old code reported a drop of exactly 0.000 with a spread of 0.000 for every feature,
    # which reads as "this feature does not matter" rather than "nothing could be measured".
    small = generate(SyntheticConfig(subjects=8, features=10, informative_features=2))
    result = discover(engine_inputs(small), cv_folds=2)
    primary = next(model for model in result.models if model.name == result.primary_model)
    assert primary.held_out.sample_count == 2
    assert [feature.permutation_importance for feature in primary.features] == [None] * 10
    assert [feature.permutation_sd for feature in primary.features] == [None] * 10
    assert all(candidate.permutation_importance is None for candidate in result.candidates)
