"""The compound activity engine."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel

from nexus import chem
from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound, load_compounds
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.engines.activity.analysis import (
    baseline_score,
    build_estimator,
    domain_scores,
    evaluate,
    feature_importance,
    fit_estimator,
    pooled_metrics,
    prediction_rows,
    shuffled_scores,
)
from nexus.engines.activity.domain import fingerprints
from nexus.engines.activity.features import as_standardised, featurise, scaffold_groups
from nexus.engines.activity.pairs import cliffs, matched_pairs, transformations
from nexus.engines.activity.schemas import (
    ActivityCliff,
    ActivityConfig,
    ActivityResult,
    ActivityValidationResult,
    DomainSummary,
    FeatureImportance,
    MatchedPairs,
    Performance,
    SubstitutionEffect,
)
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput, TrainedModel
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

MINIMUM_COMPOUNDS = 20
# How many training structures a model carries for a later applicability check.
STORED_STRUCTURES = 2000
REPORTED_FEATURES = 20
# Both comparisons need the same margin. Beating a featureless model by a hundredth of an
# r2, with both of them below zero, is not evidence of anything.
CLEARLY_BETTER = 0.05
LIMITATIONS = [
    "A model of an activity column is a model of that assay, in that laboratory, on compounds like "
    "these. It says nothing about activity in a cell, an animal or a person.",
    "Folds are split by Bemis-Murcko scaffold, so the scores describe transfer to an unseen "
    "series. They are lower than a random split would give, and the random split is the "
    "misleading one.",
    "Predictions outside the chemistry of this set are extrapolation. Nothing here measures how "
    "far a new compound is from the training set before answering.",
    "The shuffled-label repeats say what this procedure scores when there is nothing to learn. A "
    "real score close to the shuffled one means the model found nothing, whatever its value.",
    "Permutation importance says which features this fitted model relies on, not which chemistry "
    "causes the activity.",
    "No applicability domain, no uncertainty on a single prediction, and no calibration of "
    "predicted probabilities beyond what the fold scores show.",
    "Nothing here is evidence of a therapeutic effect, and this model must not be used to choose "
    "what to give to a person or an animal.",
]


def _activities(
    compounds: Sequence[Compound], config: ActivityConfig
) -> tuple[NDArray[np.float64], float | None]:
    """The activity column, as classes if the config sets a threshold."""
    raw = []
    missing = []
    for item in compounds:
        value = item.properties.get(config.activity_column)
        try:
            raw.append(float(str(value).strip()))
        except (TypeError, ValueError):
            missing.append(item.identifier)
    if missing:
        raise InvalidInputError(
            f"{many(len(missing), 'compound')} {agree(len(missing), 'has', 'have')} no usable "
            f"value in column "
            f"{config.activity_column!r}, such as {', '.join(missing[:5])}"
        )
    values = np.array(raw, dtype=np.float64)
    if config.task == "regression":
        if float(values.std()) == 0.0:
            raise InvalidInputError(
                f"Every compound has the same value in {config.activity_column!r}, so there is "
                "nothing to model."
            )
        return values, None
    threshold = config.active_above
    if threshold is None:  # pragma: no cover - the config validator refuses this
        raise InvalidInputError("classification needs active_above")
    labels = (values > threshold).astype(np.float64)
    share = float(labels.mean())
    if share in (0.0, 1.0):
        raise InvalidInputError(
            f"The threshold {threshold} puts every compound in one class. Choose a threshold "
            f"inside the range {values.min():.3g} to {values.max():.3g}."
        )
    return labels, share


_REPORTED_SUBSTITUTIONS = 25
_REPORTED_CLIFFS = 25


def _matched_pairs(
    compounds: Sequence[Compound], values: NDArray[np.float64], config: ActivityConfig
) -> MatchedPairs | None:
    """None when there are no pairs."""
    activity = pd.Series(values, index=[item.identifier for item in compounds])
    pairs = matched_pairs(compounds, activity)
    if not pairs:
        return None
    steep = cliffs(pairs, config.cliff_above)
    summarised = transformations(pairs, config.minimum_pairs)
    return MatchedPairs(
        compared=len(pairs),
        cores=len({pair.core for pair in pairs}),
        substitutions_found=len(summarised),
        cliffs_found=len(steep),
        substitutions=[
            SubstitutionEffect(
                from_group=item.from_group,
                to_group=item.to_group,
                pairs=item.pairs,
                cores=item.cores,
                mean_change=item.mean_change,
                sd_change=item.sd_change,
                largest_change=item.largest_change,
                same_direction=item.same_direction,
                consistent=item.consistent,
            )
            for item in summarised[:_REPORTED_SUBSTITUTIONS]
        ],
        cliffs=[
            ActivityCliff(
                first=pair.first,
                second=pair.second,
                from_group=pair.from_group,
                to_group=pair.to_group,
                first_activity=pair.first_activity,
                second_activity=pair.second_activity,
                change=pair.change,
            )
            for pair in steep[:_REPORTED_CLIFFS]
        ],
        cliff_above=config.cliff_above,
    )


class CompoundActivityEngine:
    kind: ClassVar[str] = "compound_activity"
    modality: ClassVar[Modality] = Modality.COMPOUND
    config_type: ClassVar[type[EngineConfig]] = ActivityConfig
    result_type: ClassVar[type[BaseModel]] = ActivityResult

    def run(self, config: ActivityConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        compounds = load_compounds(inputs.manifest, inputs.files, reading)
        if len(compounds) < MINIMUM_COMPOUNDS:
            raise InvalidInputError(
                f"{many(len(compounds), 'compound')} is too few to model; at least "
                f"{MINIMUM_COMPOUNDS} are "
                "needed before a held-out score means anything."
            )
        labels, active_share = _activities(compounds, config)

        inputs.report_stage("features")
        # Fitted on the standard form, so that a prediction does not depend on how a supplier drew
        # the structure; the context records that, and validation repeats it.
        compounds = as_standardised(compounds)
        features, names = featurise(
            compounds, fingerprints=config.use_fingerprints, descriptors=config.use_descriptors
        )
        groups = scaffold_groups(compounds)

        found = None
        if config.matched_pairs and config.task == "regression":
            inputs.report_stage("matched pairs")
            found = _matched_pairs(compounds, labels, config)

        inputs.report_stage("cross-validation")
        prints = fingerprints(compounds)
        outcome = evaluate(config, features, labels, groups, n_jobs=inputs.n_jobs, prints=prints)
        baseline = baseline_score(config, labels, groups)

        inputs.report_stage("shuffled labels")
        shuffled = shuffled_scores(config, features, labels, groups, n_jobs=inputs.n_jobs)

        inputs.report_stage("final model")
        final = fit_estimator(build_estimator(config, n_jobs=inputs.n_jobs), features, labels)
        importance = feature_importance(
            final,
            features,
            labels,
            names,
            top=REPORTED_FEATURES,
            seed=config.seed,
            n_jobs=inputs.n_jobs,
        )

        scores = [fold.score for fold in outcome.folds]
        # A fold whose held-out compounds all fall on one side of the threshold gives no AUROC.
        # Averaging over the rest beats letting one such fold turn every number into nan.
        usable = [score for score in scores if score is not None]
        if not usable:
            # A result carrying nan is not a result: it breaks strict JSON, and there is nothing in
            # it to read as performance either way.
            raise InvalidInputError(
                f"No fold could be scored: every one of {len(scores)} held out compounds that were "
                "all one class, so no auroc can be taken anywhere. Folds are split by scaffold, so "
                "a threshold that falls outside a scaffold's own range does this. Use a threshold "
                "nearer the middle of the activities, or fewer folds."
            )
        mean_score = float(np.mean(usable))
        shuffled_mean = float(np.mean(shuffled)) if shuffled else None
        performance = Performance(
            metric="auroc" if config.task == "classification" else "r2",
            mean=mean_score,
            lowest=float(np.min(usable)),
            highest=float(np.max(usable)),
            folds_scored=len(usable),
            folds_unscorable=len(scores) - len(usable),
            baseline=baseline,
            shuffled_mean=shuffled_mean,
            shuffled_lowest=float(np.min(shuffled)) if shuffled else None,
            shuffled_highest=float(np.max(shuffled)) if shuffled else None,
            beats_baseline=mean_score > baseline + CLEARLY_BETTER,
            beats_shuffled=(None if not shuffled else mean_score > max(shuffled) + CLEARLY_BETTER),
        )
        inside_score, outside_score = domain_scores(outcome, config)
        similarity = outcome.nearest_similarity
        domain = DomainSummary(
            threshold=config.inside_domain_above,
            median_similarity=float(np.median(similarity)),
            lowest_similarity=float(np.min(similarity)),
            inside_count=int(np.sum(similarity >= config.inside_domain_above)),
            outside_count=int(np.sum(similarity < config.inside_domain_above)),
            inside_score=inside_score,
            outside_score=outside_score,
        )
        warnings = reading + _warnings(
            performance, domain, config, len(set(groups.tolist())), len(compounds)
        )
        result = ActivityResult(
            compound_count=len(compounds),
            scaffold_count=len(set(groups.tolist())),
            task=config.task,
            activity_column=config.activity_column,
            active_fraction=active_share,
            feature_count=features.shape[1],
            folds=outcome.folds,
            performance=performance,
            extra_metrics=pooled_metrics(outcome, config),
            domain=domain,
            matched_pairs=found,
            top_features=[
                FeatureImportance(name=name, importance=value) for name, value in importance
            ],
            predictions=prediction_rows(
                compounds,
                outcome.truth,
                outcome.predictions,
                outcome.nearest_similarity,
                config.inside_domain_above,
            ),
            methods=_methods(config),
            warnings=warnings,
            limitations=LIMITATIONS,
        )
        return EngineOutput(
            result,
            models=[
                TrainedModel(
                    name=f"{config.estimator}_{config.task}",
                    estimator=final,
                    context={
                        "dataset_id": inputs.manifest.dataset_id,
                        "features": names,
                        "uses_fingerprints": config.use_fingerprints,
                        "uses_descriptors": config.use_descriptors,
                        "fingerprint": {
                            "kind": "morgan",
                            "radius": chem.MORGAN_RADIUS,
                            "bits": chem.MORGAN_BITS,
                        }
                        if config.use_fingerprints
                        else None,
                        "standardisation": "largest fragment, neutralised, canonical tautomer",
                        "applicability_domain": {
                            "measure": "tanimoto to the nearest training compound",
                            "inside_above": config.inside_domain_above,
                            "training_compounds": len(compounds),
                            # Only stored for small sets. Bigger ones can be looked up from the
                            # provenance.
                            "training_smiles": (
                                [item.standard.smiles for item in compounds]
                                if len(compounds) <= STORED_STRUCTURES
                                else None
                            ),
                        },
                        "activity_column": config.activity_column,
                        "task": config.task,
                        "active_above": config.active_above,
                    },
                    metrics={
                        "metric": performance.metric,
                        "mean": performance.mean,
                        "baseline": performance.baseline,
                        "shuffled_mean": performance.shuffled_mean,
                        **result.extra_metrics,
                    },
                    is_primary=True,
                )
            ],
        )

    def render_model_card(
        self,
        name: str,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
        validations: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    ) -> str:
        parsed = ActivityResult.model_validate(result)
        performance = parsed.performance
        rows = _validation_rows(validations)
        lines = [
            f"# Model card: {escape(name)}",
            "",
            BANNER,
            "",
            "## Purpose",
            "",
            *bullets(
                [
                    f"Predicts `{escape(parsed.activity_column)}` from the structure, as a "
                    f"{parsed.task} task",
                    "Intended use: ranking and triage within research on this assay, and as a "
                    "baseline for better models",
                    "Prohibited uses: deciding what to give to a person or an animal, any "
                    "clinical or veterinary decision, and any claim of a therapeutic effect",
                ]
            ),
            *dataset_section(manifest, provenance),
            "## Training",
            "",
            *bullets(
                [
                    f"{parsed.compound_count} compounds over {parsed.scaffold_count} "
                    "Bemis-Murcko scaffolds",
                    "Structures standardised first: largest fragment, neutralised, canonical "
                    "tautomer",
                    f"{parsed.feature_count} features",
                    *parsed.methods,
                ]
            ),
            "## Performance on compounds it had not seen",
            "",
            *bullets(
                [
                    f"{performance.metric}: {number(performance.mean, 3)} across "
                    f"{len(parsed.folds)} folds split by scaffold",
                    f"A model with no features: {number(performance.baseline, 3)}",
                    f"The same evaluation with the labels shuffled: "
                    f"{number(performance.shuffled_mean, 3)}",
                    (
                        "Both comparisons are beaten, so the model learnt something that "
                        "transfers to an unseen series."
                        if performance.found_signal
                        else "The comparisons are not both beaten, so nothing here is evidence "
                        "that the model learnt anything that transfers."
                    ),
                ]
            ),
            "## Where it applies",
            "",
            *bullets(_domain_lines(parsed.domain, performance.metric)),
            "## Independent sets",
            "",
            *(
                table(["Dataset", "Compounds", performance.metric, "Applicability"], rows)
                if rows
                else [
                    "No independent set has been evaluated. The scores above come from the "
                    "training set's own folds, which is not the same as transferring to another "
                    "laboratory's compounds and assay.",
                    "",
                ]
            ),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = ActivityResult.model_validate(result)
        performance = parsed.performance
        lines = [
            "# Compound activity report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## What was modelled",
            "",
            *bullets(
                [
                    f"{parsed.compound_count} compounds over {parsed.scaffold_count} scaffolds",
                    f"Target: `{escape(parsed.activity_column)}` as a {parsed.task} task"
                    + (
                        f", {number(100 * parsed.active_fraction, 1)}% active"
                        if parsed.active_fraction is not None
                        else ""
                    ),
                    f"{parsed.feature_count} features",
                ]
            ),
            "## Held-out performance",
            "",
            *bullets(
                [
                    f"{performance.metric} across folds: {number(performance.mean, 3)} "
                    f"(lowest {number(performance.lowest, 3)}, "
                    f"highest {number(performance.highest, 3)})"
                    + (
                        f", over the {performance.folds_scored} of "
                        f"{performance.folds_scored + performance.folds_unscorable} folds that "
                        "could be scored"
                        if performance.folds_unscorable
                        else ""
                    ),
                    f"A model with no features scores {number(performance.baseline, 3)}",
                    (
                        "Taken together, that is evidence of something learnt."
                        if performance.found_signal
                        else "Taken together, that is not evidence of anything learnt."
                    ),
                    (
                        f"With the labels shuffled: {number(performance.shuffled_mean, 3)} on "
                        f"average, {number(performance.shuffled_lowest, 3)} to "
                        f"{number(performance.shuffled_highest, 3)} across the repeats. The "
                        "highest of them is what the model has to beat"
                        if performance.shuffled_mean is not None
                        else "The labels were not shuffled, so there is no null to compare against"
                    ),
                ]
            ),
            "## Folds",
            "",
            *table(
                ["Fold", "Train", "Test", "Test scaffolds", performance.metric, "RMSE"],
                [
                    [
                        str(fold.fold),
                        str(fold.train_compounds),
                        str(fold.test_compounds),
                        str(fold.test_scaffolds),
                        number(fold.score, 3) if fold.score is not None else "not scored",
                        number(fold.error, 3) if fold.error is not None else "n/a",
                    ]
                    for fold in parsed.folds
                ],
            ),
            "## Pooled held-out metrics",
            "",
            *table(
                ["Metric", "Value"],
                [[name, number(value, 3)] for name, value in sorted(parsed.extra_metrics.items())],
            ),
            "## Applicability domain",
            "",
            *bullets(_domain_lines(parsed.domain, parsed.performance.metric)),
            *_matched_pair_section(parsed),
            "## Features this model relies on",
            "",
            *table(
                ["Feature", "Cost of shuffling it"],
                [
                    [escape(item.name), number(item.importance, 4)]
                    for item in parsed.top_features
                    if item.importance > 0
                ],
            ),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)


def _matched_pair_section(parsed: ActivityResult) -> list[str]:
    found = parsed.matched_pairs
    if found is None:
        return []
    column = parsed.activity_column
    lines = [
        "## What one substitution does",
        "",
        f"{found.compared} comparisons of two compounds differing by a single substituent, over "
        f"{found.cores} cores. Two compounds that can be cut in more than one place give one "
        f"comparison per cut, so a count here is of cuts, not of distinct compound pairs. Every "
        f"number below is a difference between two measured values of {escape(column)}, not a "
        'prediction. "Same way" counts the pairs that moved the way the mean did; '
        '"mean over spread" asks whether the mean is bigger than the spread around it. They '
        "are different questions and a substitution can pass one and fail the other."
        + (
            f" {many(found.substitutions_found, 'substitution')} were summarised; the "
            f"{len(found.substitutions)} most common are below."
            if len(found.substitutions) < found.substitutions_found
            else ""
        ),
        "",
        *table(
            [
                "From",
                "To",
                "Pairs",
                "Cores",
                "Mean change",
                "Spread",
                "Largest",
                "Same way",
                "Mean over spread",
            ],
            [
                [
                    escape(item.from_group),
                    escape(item.to_group),
                    str(item.pairs),
                    str(item.cores),
                    number(item.mean_change, 3),
                    number(item.sd_change, 3),
                    number(item.largest_change, 3),
                    f"{item.same_direction} of {item.pairs}",
                    "yes" if item.consistent else "no",
                ]
                for item in found.substitutions
            ],
        ),
        "",
        "How much the last column is worth depends on the pairs beside it. Over 24 generated "
        "chemistries whose activity had been shuffled, so that no substitution did anything, "
        '"mean over spread" came out yes for 31% of substitutions resting on three pairs, 28% at '
        "four, 14% at five, and none of the 25 resting on ten or more. Three pairs is the fewest "
        "`minimum_pairs` allows, so a yes on three is close to a coin toss.",
    ]
    if found.cliffs:
        lines += [
            "",
            f"{many(found.cliffs_found, 'pair')} move {escape(column)} by more than "
            f"{found.cliff_above} on one substitution. A model fitted on structure is most "
            "likely to be wrong about these, because the two compounds look nearly the same to "
            "it."
            + (
                f" The {len(found.cliffs)} largest are below."
                if len(found.cliffs) < found.cliffs_found
                else ""
            ),
            "",
            *table(
                ["Compound", "Compound", "From", "To", "Change"],
                [
                    [
                        escape(item.first),
                        escape(item.second),
                        escape(item.from_group),
                        escape(item.to_group),
                        number(item.change, 3),
                    ]
                    for item in found.cliffs
                ],
            ),
        ]
    return lines


def _domain_lines(domain: DomainSummary, metric: str) -> list[str]:
    lines = [
        f"Nearest training neighbour, by Tanimoto similarity: median "
        f"{number(domain.median_similarity, 3)}, lowest {number(domain.lowest_similarity, 3)}",
        f"{domain.inside_count} held-out compounds were at or above {domain.threshold} and "
        f"{domain.outside_count} below it",
    ]
    if domain.inside_score is not None:
        outside = (
            f"{number(domain.outside_score, 3)} outside"
            if domain.outside_score is not None
            else "too few compounds to score outside"
        )
        lines.append(f"{metric} inside the domain: {number(domain.inside_score, 3)}; {outside}")
    lines.append(
        "A prediction for a compound below the threshold is extrapolation, whatever value the "
        "model returns for it."
    )
    return lines


def _validation_rows(
    validations: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> list[list[str]]:
    rows = []
    for result, provenance in validations:
        parsed = ActivityValidationResult.model_validate(result)
        dataset = provenance.get("dataset", {})
        rows.append(
            [
                f"{escape(str(dataset.get('dataset_id', 'unknown')))}, "
                f"version {dataset.get('version', '?')}",
                str(parsed.compound_count),
                number(parsed.external_score, 3),
                f"{parsed.domain.inside_count} inside the domain",
            ]
        )
    return rows


def _methods(config: ActivityConfig) -> list[str]:
    features = []
    if config.use_fingerprints:
        features.append(
            f"Morgan fingerprints (radius {chem.MORGAN_RADIUS}, {chem.MORGAN_BITS} bits)"
        )
    if config.use_descriptors:
        features.append("RDKit descriptors")
    return [
        f"Features: {' and '.join(features)}",
        (
            f"Model: random forest, {config.trees} trees"
            if config.estimator == "random_forest"
            else "Model: a scaled linear model (ridge, or logistic for classification)"
        ),
        f"Evaluation: {config.cv_folds}-fold cross-validation grouped by Bemis-Murcko scaffold, so "
        "no scaffold appears in both the training and the test part of a fold",
        f"Null: the same evaluation repeated {config.shuffled_repeats} times with the labels "
        "shuffled between compounds",
        "Importance: permutation importance on the model fitted to every compound",
        f"Applicability domain: Tanimoto similarity to the nearest compound the fold was trained "
        f"on, inside at {config.inside_domain_above} and above",
    ]


def _warnings(
    performance: Performance,
    domain: DomainSummary,
    config: ActivityConfig,
    scaffolds: int,
    compounds: int,
) -> list[str]:
    warnings = []
    if performance.folds_unscorable:
        warnings.append(
            f"{many(performance.folds_unscorable, 'fold')} of "
            f"{performance.folds_unscorable + performance.folds_scored} held out compounds that "
            f"were all one class, so no {performance.metric} could be taken there. The score "
            + (
                f"below is the mean over the {performance.folds_scored} that could be scored."
                if performance.folds_scored
                else "could not be taken at all, which is why it is missing rather than low."
            )
            + " Splitting by scaffold is what does it: a scaffold's compounds can sit on one side "
            "of the threshold together."
        )
    if not performance.found_signal:
        warnings.append(
            f"The model scores {number(performance.mean, 3)}, a model with no features scores "
            f"{number(performance.baseline, 3)} and shuffled labels score "
            f"{number(performance.shuffled_mean, 3)}. On this data the procedure found nothing "
            "that transfers to an unseen scaffold, so no prediction from it should be used."
        )
    if (
        performance.shuffled_highest is not None
        and performance.shuffled_lowest is not None
        and performance.shuffled_highest - performance.shuffled_lowest > CLEARLY_BETTER
    ):
        warnings.append(
            f"The {many(config.shuffled_repeats, 'shuffled-label run')} scored "
            f"{number(performance.shuffled_lowest, 3)} to "
            f"{number(performance.shuffled_highest, 3)}, a spread wider than the "
            f"{CLEARLY_BETTER} margin the model is asked to beat the highest of them by. The "
            "control is therefore decided by which shuffle landed highest as much as by the model. "
            "Measured on eight cohorts whose labels carried nothing, a dead target was called a "
            "finding 20% of the time at three repeats, 13% at five, 7% at ten and 4% at twenty, so "
            "raise shuffled_repeats before reading a close call either way."
        )
    if performance.lowest < 0 and config.task == "regression":
        warnings.append(
            f"At least one fold has a negative R-squared ({number(performance.lowest, 3)}), which "
            "means that on that series the model is worse than predicting the training mean."
        )
    if domain.inside_count == 0:
        warnings.append(
            f"No held-out compound had a training neighbour at a Tanimoto similarity of "
            f"{domain.threshold} or above (median {number(domain.median_similarity, 3)}). Every "
            "score here is extrapolation to chemistry the fold had not seen, which is what "
            "splitting by scaffold asks of the model; read the scores as that, not as accuracy on "
            "compounds like the training set."
        )
    if domain.outside_count and domain.inside_score is not None:
        comparison = (
            f"{number(domain.outside_score, 3)} outside it"
            if domain.outside_score is not None
            else "too few to score outside it"
        )
        warnings.append(
            f"{domain.outside_count} of {compounds} held-out compounds had no training neighbour "
            f"above a Tanimoto similarity of {domain.threshold}. The model scores "
            f"{number(domain.inside_score, 3)} inside its applicability domain and {comparison}."
        )
    if scaffolds < compounds / 3:
        warnings.append(
            f"{many(compounds, 'compound')} {agree(compounds, 'shares', 'share')} only "
            f"{many(scaffolds, 'scaffold')}, so the folds are few, large "
            "and uneven, and the scores vary accordingly."
        )
    return warnings
