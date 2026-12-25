"""The activity model on data where activity = 5 + 0.4 * logP + noise."""

import json
import math
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import skops.io

from nexus.chem import canonical_smiles, parse, standardise
from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound, load_compounds
from nexus.datasets.synthetic_compounds import (
    TABLE_NAME,
    SyntheticCompoundConfig,
    SyntheticCompounds,
    generate_compounds,
)
from nexus.engines.activity import analysis as analysis_module
from nexus.engines.activity.analysis import baseline_score, folds_by_scaffold
from nexus.engines.activity.domain import fingerprints, nearest_similarity
from nexus.engines.activity.engine import CompoundActivityEngine
from nexus.engines.activity.features import DESCRIPTORS, featurise, scaffold_groups
from nexus.engines.activity.schemas import (
    ActivityConfig,
    ActivityResult,
    ActivityValidationConfig,
    ActivityValidationResult,
)
from nexus.engines.activity.validation import CompoundActivityValidationEngine
from nexus.engines.base import EngineInputs, TrainedModel
from nexus.experiments.model_store import _ALLOWED_TYPES as ALLOWED_TYPES
from nexus.experiments.worker import stored_form
from nexus.figures.specs import figures_for

pytestmark = pytest.mark.scientific

# Most tests use descriptors alone: the point they check does not depend on the 2048 fingerprint
# columns, and permutation importance over those columns dominates the running time.
SETTINGS: dict[str, object] = {
    "cv_folds": 3,
    "trees": 60,
    "shuffled_repeats": 2,
    "use_fingerprints": False,
}


PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.12.3", "platform": "linux", "packages": {"rdkit": "2026.9.3"}},
    "config": {"activity_column": "activity"},
}


def compounds_from(smiles: list[str]) -> list[Compound]:
    """Parse a few structures without going through a dataset."""
    parsed = []
    for index, item in enumerate(smiles):
        molecule = parse(item)
        assert molecule is not None, item
        parsed.append(
            Compound(
                f"C{index}", item, canonical_smiles(molecule), molecule, {}, standardise(molecule)
            )
        )
    return parsed


def written(tmp_path: Path, data: SyntheticCompounds) -> dict[str, Path]:
    data.write(tmp_path)
    return {TABLE_NAME: tmp_path / TABLE_NAME}


def inputs_for(tmp_path: Path, series: int = 6, members: int = 6, seed: int = 1) -> EngineInputs:
    data = generate_compounds(SyntheticCompoundConfig(seed=seed, series=series, members=members))
    return EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)


def run(inputs: EngineInputs, **changes: object) -> ActivityResult:
    config = ActivityConfig(**{"activity_column": "activity", **SETTINGS, **changes})
    output = CompoundActivityEngine().run(config, inputs)
    return ActivityResult.model_validate(output.result.model_dump())


def test_the_model_recovers_the_planted_relationship(tmp_path: Path) -> None:
    # 36 compounds is not enough to count on: over eight cohorts the forest beat the featureless
    # model on six of them, and on 72 it beat it on all eight. log_p came out top on all sixteen.
    result = run(inputs_for(tmp_path, members=12), use_fingerprints=True)
    assert result.feature_count == 2048 + len(DESCRIPTORS)
    assert result.performance.metric == "r2"
    assert result.performance.mean > result.performance.baseline
    assert result.performance.found_signal
    # logP is what the activity was built from, so it must be the feature the model leans on.
    assert result.top_features[0].name == "log_p"


def test_a_shuffled_target_is_not_learned(tmp_path: Path) -> None:
    """With the relationship removed, the honest answer is a score no better than the null."""
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=6))
    generator = np.random.default_rng(0)
    data.table["activity"] = generator.permutation(data.table["activity"].to_numpy())
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    result = run(inputs)
    assert result.performance.mean < 0.3
    assert not result.performance.found_signal
    assert any("found nothing" in warning for warning in result.warnings)


def test_beating_the_baseline_by_a_hair_is_not_a_finding(tmp_path: Path) -> None:
    """This permutation scores above the featureless model, and both are useless.

    Landing just above the baseline is the cohort's doing, not the engine's: over eight sets of
    compounds the permuted margin was +0.006, -0.556, -0.253, -0.385, -0.382, -0.454, -0.048 and
    +0.017, so two came out a hair above and the rest well below. `found_signal` was False on all
    eight, which is the part that has to hold everywhere. Seed 0 is the cohort measured here.
    """
    data = generate_compounds(SyntheticCompoundConfig(seed=0, series=6, members=10))
    generator = np.random.default_rng(0)
    data.table["activity"] = generator.permutation(data.table["activity"].to_numpy())
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    result = run(inputs)
    performance = result.performance
    assert performance.baseline < performance.mean < performance.baseline + 0.05
    assert not performance.beats_baseline
    assert not performance.found_signal


def test_folds_never_divide_a_scaffold(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=6))
    compounds = load_compounds(data.manifest, written(tmp_path, data))
    features, _ = featurise(compounds, fingerprints=False, descriptors=True)
    groups = scaffold_groups(compounds)
    labels = np.arange(len(compounds), dtype=float)
    config = ActivityConfig(activity_column="activity", **SETTINGS)
    seen = 0
    for train, test in folds_by_scaffold(config, features, labels, groups):
        assert not set(groups[train].tolist()) & set(groups[test].tolist())
        seen += len(test)
    assert seen == len(compounds)


def test_a_featureless_baseline_is_reported_fold_by_fold(tmp_path: Path) -> None:
    """Predicting the training mean on an unseen series can be worse than useless."""
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=6))
    compounds = load_compounds(data.manifest, written(tmp_path, data))
    groups = scaffold_groups(compounds)
    labels = np.array([float(item.properties["activity"]) for item in compounds], dtype=np.float64)
    config = ActivityConfig(activity_column="activity", **SETTINGS)
    assert baseline_score(config, labels, groups) < 0.0


def test_classification_needs_a_threshold() -> None:
    with pytest.raises(ValueError, match="active_above"):
        ActivityConfig(activity_column="activity", task="classification")


def test_classification_scores_a_threshold_split(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=6))
    median = float(data.table["activity"].astype(float).median())
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    result = run(inputs, task="classification", active_above=median)
    assert result.performance.metric == "auroc"
    assert result.active_fraction == pytest.approx(0.5, abs=0.1)
    assert result.performance.baseline == 0.5
    assert set(result.extra_metrics) == {"auroc", "accuracy", "active_fraction"}


def test_a_threshold_outside_the_range_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="one class"):
        run(inputs_for(tmp_path), task="classification", active_above=1000.0)


def test_a_missing_activity_column_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="no usable value"):
        run(inputs_for(tmp_path), activity_column="potency")


def test_too_few_compounds_are_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="too few to model"):
        run(inputs_for(tmp_path, series=2, members=3))


def test_too_few_scaffolds_for_the_folds_are_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="distinct scaffolds"):
        run(inputs_for(tmp_path, series=2, members=12), cv_folds=6)


def test_descriptors_alone_are_the_only_columns(tmp_path: Path) -> None:
    result = run(inputs_for(tmp_path))
    assert result.feature_count == len(DESCRIPTORS)
    assert {item.name for item in result.top_features} <= set(DESCRIPTORS)


def test_fingerprints_alone_also_work(tmp_path: Path) -> None:
    result = run(inputs_for(tmp_path), use_fingerprints=True, use_descriptors=False)
    assert result.feature_count == 2048
    assert all(item.name.startswith("bit_") for item in result.top_features)


def test_the_run_returns_a_model_that_can_be_stored(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=6))
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    config = ActivityConfig(**{"activity_column": "activity", **SETTINGS, "use_fingerprints": True})
    output = CompoundActivityEngine().run(config, inputs)
    (model,) = output.models
    assert model.is_primary
    assert model.context["fingerprint"]["bits"] == 2048
    assert model.context["activity_column"] == "activity"
    assert model.metrics["metric"] == "r2"


def test_the_report_states_the_split_and_the_null(tmp_path: Path) -> None:
    inputs = inputs_for(tmp_path)
    result = run(inputs)
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.12.3", "platform": "linux", "packages": {"rdkit": "2026.9.3"}},
        "config": {"activity_column": "activity"},
    }
    report = CompoundActivityEngine().render_report(
        result.model_dump(), inputs.manifest, provenance
    )
    assert "grouped by Bemis-Murcko scaffold" in report
    assert "With the labels shuffled" in report
    assert "says nothing about activity in a cell" in report
    assert "Features this model relies on" in report


def test_a_compound_is_most_similar_to_itself() -> None:
    """The similarity measure must be 1 against a copy and lower against something else."""
    same = compounds_from(["CCO", "CCO"])
    assert nearest_similarity(fingerprints(same[:1]), fingerprints(same[1:])) == pytest.approx(1.0)
    different = compounds_from(["CCO", "c1ccc2c(c1)ncc(n2)C(=O)Nc1ccccc1"])
    assert nearest_similarity(fingerprints(different[:1]), fingerprints(different[1:]))[0] < 0.2


def test_no_reference_compounds_means_no_similarity() -> None:
    assert nearest_similarity(fingerprints(compounds_from(["CCO"])), []) == pytest.approx(0.0)


def test_the_domain_is_measured_against_the_training_fold(tmp_path: Path) -> None:
    result = run(inputs_for(tmp_path))
    domain = result.domain
    assert domain.threshold == 0.4
    assert domain.lowest_similarity is not None
    assert domain.median_similarity is not None
    assert 0.0 <= domain.lowest_similarity <= domain.median_similarity <= 1.0
    assert domain.inside_count + domain.outside_count == result.compound_count
    # Scaffold splitting is what makes these compounds distant: the series are held out whole.
    assert domain.outside_count > 0


def test_the_report_marks_extrapolation(tmp_path: Path) -> None:
    inputs = inputs_for(tmp_path)
    report = CompoundActivityEngine().render_report(
        run(inputs).model_dump(), inputs.manifest, PROVENANCE
    )
    assert "Applicability domain" in report
    assert "is extrapolation" in report


def test_a_threshold_nobody_can_meet_puts_everything_outside(tmp_path: Path) -> None:
    result = run(inputs_for(tmp_path), inside_domain_above=1.0)
    assert result.domain.inside_count == 0
    assert result.domain.outside_count == result.compound_count
    # With nothing inside the domain there is nothing to compare against, so no score is claimed.
    assert result.domain.inside_score is None
    assert any("Every score here is extrapolation" in warning for warning in result.warnings)


def trained_on(tmp_path: Path, **changes: object) -> tuple[TrainedModel, SyntheticCompounds]:
    """Fit a model on one generated set and return it with the data it was fitted on.

    Seed 0 on purpose, here and in `independent_set`: how far a score falls from one chemistry to
    another is the cohort's business. Over six pairs of sets the external score came out below the
    internal one on five, seed 1 being the exception because its internal score was the worst of
    the six. What held on all six is what the tests below lean on: the order transfers (Pearson
    +0.38 to +0.77), one scaffold is shared, and most of the second set sits outside the domain.
    """
    data = generate_compounds(
        SyntheticCompoundConfig(dataset_id="training-set", series=4, members=6, seed=0)
    )
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path / "a", data), n_jobs=1)
    config = ActivityConfig(**{"activity_column": "activity", **SETTINGS, **changes})
    output = CompoundActivityEngine().run(config, inputs)
    return output.models[0], data


def independent_set(tmp_path: Path) -> EngineInputs:
    """A second set from different cores, so its scaffolds are not the training ones."""
    data = generate_compounds(
        SyntheticCompoundConfig(
            dataset_id="other-set", series=2, members=12, first_series=4, seed=0
        )
    )
    return EngineInputs(manifest=data.manifest, files=written(tmp_path / "b", data), n_jobs=1)


def test_a_model_is_scored_on_an_independent_set(tmp_path: Path) -> None:
    model, _ = trained_on(tmp_path)
    result = ActivityValidationResult.model_validate(
        CompoundActivityValidationEngine()
        .run(
            ActivityValidationConfig(model_id=uuid4()),
            replace(independent_set(tmp_path), model=model),
        )
        .result.model_dump()
    )
    assert result.training_dataset == "training-set"
    assert result.compound_count == 24
    assert result.metric == "r2"
    assert set(result.extra_metrics) == {"r2", "rmse", "mae", "pearson_r"}
    # The order transfers but the scale doesn't: a forest can't predict outside its training range.
    # So R2 is negative here.
    assert result.extra_metrics["pearson_r"] > 0.3
    assert result.external_score < result.internal_score
    assert any("The score fell from" in warning for warning in result.warnings)
    # One new core reduces to plain benzene, and so does a training core.
    assert result.shared_scaffolds == 1
    assert any("also appear in the training set" in warning for warning in result.warnings)
    # Most of this set is far from the training chemistry, though the few benzene analogues are
    # close enough to count as inside the domain.
    assert result.domain.outside_count > result.domain.inside_count
    assert result.domain.median_similarity is not None
    assert result.domain.median_similarity < result.domain.threshold


def test_the_independent_set_keeps_its_predictions_and_draws_them(tmp_path: Path) -> None:
    """The rows were built and then dropped, because the result had nowhere to put them.

    Pydantic ignores a field a model does not declare, so `predictions=` was quietly thrown away
    and `figures_for` found nothing to draw: an independent-set run had no figure at all.
    """
    model, _ = trained_on(tmp_path)
    result = (
        CompoundActivityValidationEngine()
        .run(
            ActivityValidationConfig(model_id=uuid4()),
            replace(independent_set(tmp_path), model=model),
        )
        .result.model_dump()
    )
    assert len(result["predictions"]) == result["compound_count"]
    assert [figure.key for figure in figures_for("compound_activity_validation", result)] == [
        "activity_fit"
    ]


def test_a_model_that_kept_no_structures_says_the_distance_is_unknown(tmp_path: Path) -> None:
    """Over STORED_STRUCTURES compounds a model carries none of them, which used to write nan.

    A nan reaches the database as null and fails the schema that has to read it back, so the run
    could not be stored at all. Now the distance is simply not known, and every place that would
    have printed it says so.
    """
    model, _ = trained_on(tmp_path)
    context = dict(model.context)
    context["applicability_domain"] = dict(context["applicability_domain"]) | {
        "training_smiles": None
    }
    inputs = replace(independent_set(tmp_path), model=replace(model, context=context))
    result = (
        CompoundActivityValidationEngine()
        .run(ActivityValidationConfig(model_id=uuid4()), inputs)
        .result
    )
    assert isinstance(result, ActivityValidationResult)
    assert result.domain.median_similarity is None
    assert result.domain.lowest_similarity is None
    assert all(point.nearest_similarity is None for point in result.predictions)
    assert all(point.inside_domain is None for point in result.predictions)
    # The round trip the worker makes every result take before storing it.
    stored_form(result, "compound_activity_validation")
    figure = figures_for("compound_activity_validation", result.model_dump())[0]
    # The subtitle is wrapped into lines, so read it as one.
    assert "could not be worked out" in " ".join(figure.spec["title"]["subtitle"])
    assert "not known" in json.dumps(figure.spec)


def test_the_training_set_itself_is_refused(tmp_path: Path) -> None:
    model, data = trained_on(tmp_path)
    inputs = EngineInputs(
        manifest=data.manifest, files=written(tmp_path / "c", data), n_jobs=1, model=model
    )
    with pytest.raises(InvalidInputError, match="trained on this dataset"):
        CompoundActivityValidationEngine().run(ActivityValidationConfig(model_id=uuid4()), inputs)


def test_validation_without_a_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="needs a trained model"):
        CompoundActivityValidationEngine().run(
            ActivityValidationConfig(model_id=uuid4()), independent_set(tmp_path)
        )


def test_a_fitted_model_survives_being_stored(tmp_path: Path) -> None:
    """skops must accept every type in the pipeline, or the model cannot be loaded again."""
    model, _ = trained_on(tmp_path)
    content = skops.io.dumps(model.estimator)
    assert not set(skops.io.get_untrusted_types(data=content)) - ALLOWED_TYPES
    loaded = skops.io.loads(content, trusted=sorted(ALLOWED_TYPES))
    features = np.zeros((1, len(model.context["features"])), dtype=float)
    assert loaded.predict(features) == pytest.approx(model.estimator.predict(features))


def test_the_model_card_names_its_independent_sets(tmp_path: Path) -> None:
    inputs = inputs_for(tmp_path)
    result = run(inputs)
    engine = CompoundActivityEngine()
    card = engine.render_model_card(
        "random_forest_regression", result.model_dump(), inputs.manifest, PROVENANCE, []
    )
    assert "No independent set has been evaluated" in card
    assert "Prohibited uses" in card

    model, _ = trained_on(tmp_path)
    validation = CompoundActivityValidationEngine().run(
        ActivityValidationConfig(model_id=uuid4()),
        replace(independent_set(tmp_path), model=model),
    )
    with_set = engine.render_model_card(
        "random_forest_regression",
        result.model_dump(),
        inputs.manifest,
        PROVENANCE,
        [(validation.result.model_dump(), {"dataset": {"dataset_id": "other-set", "version": 1}})],
    )
    assert "other-set" in with_set
    assert "No independent set" not in with_set


def test_the_result_keeps_the_prediction_of_every_held_out_compound(tmp_path: Path) -> None:
    """A score is a summary of these rows, so the rows are kept and the summary checked on them."""
    result = run(inputs_for(tmp_path))
    assert len(result.predictions) == result.compound_count
    assert len({point.compound_id for point in result.predictions}) == len(result.predictions)
    inside = sum(1 for point in result.predictions if point.inside_domain)
    assert inside == result.domain.inside_count
    assert all(
        point.nearest_similarity is not None
        and point.inside_domain == (point.nearest_similarity >= result.domain.threshold)
        for point in result.predictions
    )
    # The pooled R-squared over these rows is the number the engine reports, not a second one.
    measured = np.array([point.measured for point in result.predictions])
    predicted = np.array([point.predicted for point in result.predictions])
    residual = float(((measured - predicted) ** 2).sum())
    total = float(((measured - measured.mean()) ** 2).sum())
    assert 1 - residual / total == pytest.approx(result.extra_metrics["r2"], abs=1e-9)


def test_a_single_substitution_is_found_and_its_effect_measured() -> None:
    """Pairs that differ by one group, and the mean change over them, are measured not fitted."""
    from nexus.engines.activity.pairs import cliffs, matched_pairs, transformations

    # Two cores, each carrying chlorine, fluorine and an amine at the same position.
    smiles = [
        "Clc1ccc(cc1)C(=O)Nc1ccccc1",
        "Fc1ccc(cc1)C(=O)Nc1ccccc1",
        "Nc1ccc(cc1)C(=O)Nc1ccccc1",
        "Clc1ccc(cc1)S(=O)(=O)Nc1ccccc1",
        "Fc1ccc(cc1)S(=O)(=O)Nc1ccccc1",
        "Nc1ccc(cc1)S(=O)(=O)Nc1ccccc1",
    ]
    compounds = compounds_from(smiles)
    # Chlorine 7.0, fluorine 6.5, amine 5.0, with a constant offset per core.
    values = [7.0, 6.5, 5.0, 8.0, 7.5, 6.0]
    activity = pd.Series(values, index=[item.identifier for item in compounds])
    pairs = matched_pairs(compounds, activity)
    assert len(pairs) >= 6
    assert {pair.core for pair in pairs}, "every pair keeps the core it was cut on"
    for pair in pairs:
        assert pair.from_group != pair.to_group
        assert pair.change == pytest.approx(activity[pair.second] - activity[pair.first])

    effects = {(item.from_group, item.to_group): item for item in transformations(pairs, 2)}
    chlorine_to_amine = effects[("Cl[*:1]", "N[*:1]")]
    assert chlorine_to_amine.pairs == 2
    assert chlorine_to_amine.cores == 2
    # Both cores lose exactly 2.0, so the mean is exact and the pairs agree.
    assert chlorine_to_amine.mean_change == pytest.approx(-2.0)
    assert chlorine_to_amine.sd_change == pytest.approx(0.0)
    assert chlorine_to_amine.consistent
    assert chlorine_to_amine.same_direction == 2
    assert effects[("Cl[*:1]", "F[*:1]")].mean_change == pytest.approx(-0.5)

    # A cliff is a pair above the threshold, named in the direction it was measured.
    steep = cliffs(pairs, 1.5)
    assert ("Cl[*:1]", "N[*:1]") in {(item.from_group, item.to_group) for item in steep}
    assert all(abs(item.change) > 1.5 for item in steep)
    assert cliffs(pairs, 10.0) == []
    # The same two compounds can be cut in more than one place, which is a second comparison
    # of the same measured difference, not a second measurement: here the whole ring moves.
    both_ways = [item for item in steep if {item.first, item.second} == {"C0", "C2"}]
    assert len(both_ways) == 2
    assert {item.change for item in both_ways} == {-2.0}


def test_a_transformation_seen_on_one_core_only_is_not_reported() -> None:
    """One observation is an anecdote; the table asks for several cores to agree."""
    from nexus.engines.activity.pairs import matched_pairs, transformations

    compounds = compounds_from(
        ["Clc1ccc(cc1)C(=O)Nc1ccccc1", "Fc1ccc(cc1)C(=O)Nc1ccccc1", "Brc1ccc(cc1)C(=O)Nc1ccccc1"]
    )
    activity = pd.Series([7.0, 6.5, 7.2], index=[item.identifier for item in compounds])
    pairs = matched_pairs(compounds, activity)
    assert pairs
    assert transformations(pairs, minimum_pairs=2) == []
    assert transformations(pairs, minimum_pairs=1)


def test_the_engine_reports_pairs_for_a_regression_but_not_a_classification(
    tmp_path: Path,
) -> None:
    """The change in a measured value has no meaning when the value is a class."""
    inputs = inputs_for(tmp_path, series=6, members=8)
    found = run(inputs).matched_pairs
    assert found is not None
    assert found.compared > 0
    assert found.cores > 0
    assert found.substitutions, "a generated series shares cores, so substitutions repeat"
    assert all(item.pairs >= 3 for item in found.substitutions)
    assert all(item.cores <= item.pairs for item in found.substitutions)
    # The table is ordered by how large the mean change is, strongest first.
    sizes = [abs(item.mean_change) for item in found.substitutions]
    assert sizes == sorted(sizes, reverse=True)
    assert all(abs(item.change) > found.cliff_above for item in found.cliffs)

    assert run(inputs, task="classification", active_above=5.5).matched_pairs is None
    assert run(inputs, matched_pairs=False).matched_pairs is None


def test_a_capped_list_says_how_long_it_really_was(tmp_path: Path) -> None:
    """The cliff sentence used to count the rows of a list already cut to 25, so a run with 203
    cliffs said 25 pairs moved."""
    inputs = inputs_for(tmp_path, series=6, members=20)
    result = run(inputs, cliff_above=0.5)
    found = result.matched_pairs
    assert found is not None
    assert found.cliffs_found > len(found.cliffs) == 25
    assert found.substitutions_found > len(found.substitutions) == 25
    report = CompoundActivityEngine().render_report(
        result.model_dump(mode="json"), inputs.manifest, PROVENANCE
    )
    assert f"{found.cliffs_found} pairs move" in report
    assert f"{found.substitutions_found} substitutions were summarised" in report


def test_the_report_states_that_the_changes_are_measured(tmp_path: Path) -> None:
    inputs = inputs_for(tmp_path, series=6, members=8)
    output = CompoundActivityEngine().run(
        ActivityConfig(**{"activity_column": "activity", **SETTINGS}),
        inputs,
    )
    report = CompoundActivityEngine().render_report(
        output.result.model_dump(), inputs.manifest, PROVENANCE
    )
    assert "## What one substitution does" in report
    assert "not a prediction" in report
    assert "| From | To | Pairs | Cores | Mean change |" in report.replace(
        " Spread | Largest | Agrees |", ""
    )


def test_the_independent_set_report_carries_the_result_it_describes(tmp_path: Path) -> None:
    """Nothing rendered this report until now, so nothing would have caught it drifting."""
    model, _ = trained_on(tmp_path)
    output = CompoundActivityValidationEngine().run(
        ActivityValidationConfig(model_id=uuid4()),
        replace(independent_set(tmp_path), model=model),
    )
    result = ActivityValidationResult.model_validate(output.result.model_dump())
    report = CompoundActivityValidationEngine().render_report(
        output.result.model_dump(),
        independent_set(tmp_path).manifest,
        PROVENANCE,
    )
    assert "# Compound activity: independent set" in report
    assert "training-set" in report
    assert f"{result.compound_count} compounds over {result.scaffold_count} scaffolds" in report
    assert f"{result.domain.inside_count} compounds at or above" in report
    for warning in result.warnings:
        assert warning in report
    assert "may be used to choose what to give to a person" in report
    for name in result.extra_metrics:
        assert name in report


def test_a_column_the_independent_set_does_not_carry_is_refused(tmp_path: Path) -> None:
    model, _ = trained_on(tmp_path)
    with pytest.raises(InvalidInputError, match="no usable value in column"):
        CompoundActivityValidationEngine().run(
            ActivityValidationConfig(model_id=uuid4(), activity_column="not_measured"),
            replace(independent_set(tmp_path), model=model),
        )


def test_a_classifier_whose_threshold_leaves_one_class_here_is_refused(tmp_path: Path) -> None:
    """The threshold belongs to the training set; this set sits entirely below it.

    6.2 leaves three of the training set's 24 compounds active, which is the fewest three folds
    can be built from, and sits above every compound in the other set (3.68 to 6.18).
    """
    model, _ = trained_on(tmp_path, task="classification", active_above=6.2)
    with pytest.raises(InvalidInputError, match="every compound here in one class"):
        CompoundActivityValidationEngine().run(
            ActivityValidationConfig(model_id=uuid4()),
            replace(independent_set(tmp_path), model=model),
        )


def test_a_fold_that_holds_out_one_class_says_so_instead_of_printing_nan(
    tmp_path: Path,
) -> None:
    """Found on a dead target: one such fold used to turn every number in the run into nan.

    Splitting by scaffold is what does it. A scaffold's compounds can sit on one side of the
    threshold together, and then that fold's held-out compounds are all one class, which gives no
    AUROC. The mean is now taken over the folds that could be scored.
    """
    data = generate_compounds(SyntheticCompoundConfig(seed=0, series=6, members=8))
    data.table["activity"] = np.random.default_rng(0).permutation(data.table["activity"].to_numpy())
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    result = run(inputs, task="classification", active_above=5.8, cv_folds=5)
    performance = result.performance
    assert performance.folds_unscorable == 1
    assert performance.folds_scored == 4
    assert not math.isnan(performance.mean)
    assert any("all one class" in warning for warning in result.warnings)
    report = CompoundActivityEngine().render_report(
        result.model_dump(mode="json"), inputs.manifest, PROVENANCE
    )
    assert "not scored" in report
    assert "over the 4 of 5 folds that could be scored" in report
    assert "nan" not in report
    # A result that a strict reader cannot parse is the reason the all-nan case is refused.
    json.dumps(result.model_dump(mode="json"), allow_nan=False)


def test_a_run_where_no_fold_can_be_scored_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result carrying nan is not a result: strict JSON cannot hold it.

    Reaching this on real data takes an arrangement where every fold's held-out compounds are one
    class while every training part still holds both, which the generated cohorts never managed —
    the "a training fold holds only one class" refusal catches the near misses first. So the folds
    are made unscorable directly.
    """
    monkeypatch.setattr(analysis_module, "score_predictions", lambda truth, predicted, config: None)
    with pytest.raises(InvalidInputError, match="No fold could be scored"):
        run(inputs_for(tmp_path, series=6, members=8), task="classification", active_above=5.8)


def test_a_wide_shuffled_control_says_the_verdict_rests_on_the_luckiest_shuffle(
    tmp_path: Path,
) -> None:
    """A single shuffled AUROC over five scaffold folds ran 0.20 to 0.79 across twenty repeats.

    Resampling those repeats, a dead target is called a finding 20% of the time at three, 13% at
    five, 7% at ten and 4% at twenty, so the number of repeats decides close calls.
    """
    data = generate_compounds(SyntheticCompoundConfig(seed=2, series=6, members=8))
    data.table["activity"] = np.random.default_rng(2).permutation(data.table["activity"].to_numpy())
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data), n_jobs=1)
    result = run(inputs, task="classification", active_above=5.8, shuffled_repeats=4)
    performance = result.performance
    assert performance.shuffled_lowest is not None
    assert performance.shuffled_highest is not None
    assert performance.shuffled_highest - performance.shuffled_lowest > 0.05
    assert any("which shuffle landed highest" in warning for warning in result.warnings)
    report = CompoundActivityEngine().render_report(
        result.model_dump(mode="json"), inputs.manifest, PROVENANCE
    )
    assert "The highest of them is what the model has to beat" in report


def test_the_report_prices_the_consistency_column(tmp_path: Path) -> None:
    """A yes on three pairs is close to a coin toss, so the report says what it is worth."""
    inputs = inputs_for(tmp_path, series=6, members=8)
    result = run(inputs)
    report = CompoundActivityEngine().render_report(
        result.model_dump(mode="json"), inputs.manifest, PROVENANCE
    )
    assert "mean over spread" in report
    assert "31% of substitutions resting on three pairs" in report
    assert "close to a coin toss" in report


def test_agreeing_in_direction_and_beating_the_spread_are_different_questions() -> None:
    """The report used to call the second one the first, which overstates it.

    Measured on 840 substitutions from shuffled activities: of the 62 called consistent, 18 held
    a pair that moved against the mean, and 7 whose pairs all moved one way were not called.
    """
    from nexus.engines.activity.pairs import MatchedPair, Transformation, transformations

    def effect(changes: list[float]) -> Transformation:
        pairs = [
            MatchedPair(
                core="c",
                first=f"a{index}",
                second=f"b{index}",
                from_group="X[*:1]",
                to_group="Y[*:1]",
                first_activity=0.0,
                second_activity=change,
            )
            for index, change in enumerate(changes)
        ]
        return transformations(pairs, minimum_pairs=3)[0]

    # All three rose, but one rose so much further that the mean sits inside the spread.
    one_way = effect([0.1, 0.1, 3.0])
    assert one_way.same_direction == 3
    assert not one_way.consistent

    # Two up, one down, and the mean still clears the spread.
    both_ways = effect([2.0, 2.2, -0.1])
    assert both_ways.same_direction == 2
    assert both_ways.consistent
