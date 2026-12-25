"""Score a stored activity model on compounds from somewhere else."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from nexus import chem
from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound, load_compounds
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.engines.activity.analysis import (
    Evaluation,
    pooled_metrics,
    predict,
    prediction_rows,
    score_predictions,
)
from nexus.engines.activity.domain import fingerprints, nearest_similarity
from nexus.engines.activity.features import as_standardised, featurise, scaffold_groups
from nexus.engines.activity.schemas import (
    ActivityConfig,
    ActivityValidationConfig,
    ActivityValidationResult,
    DomainSummary,
)
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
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

LIMITATIONS = [
    "One independent set cannot establish that a model transfers. It can show that it does not.",
    "A lower score here can mean a different assay, a different concentration range or different "
    "chemistry, and this run cannot tell those apart.",
    "NEXUS checks that this is a different registered dataset. It cannot tell whether the same "
    "compounds were measured again under another identifier.",
    "Nothing here is evidence of a therapeutic effect, and no prediction from this model may be "
    "used to choose what to give to a person or an animal.",
]
_LARGE_DROP = 0.2


def _activity_values(
    compounds: Sequence[Compound], column: str, context: Mapping[str, Any]
) -> np.ndarray:
    """Uses the training threshold for a classifier."""
    values = []
    missing = []
    for item in compounds:
        try:
            values.append(float(str(item.properties.get(column)).strip()))
        except (TypeError, ValueError):
            missing.append(item.identifier)
    if missing:
        raise InvalidInputError(
            f"{many(len(missing), 'compound')} {agree(len(missing), 'has', 'have')} no usable "
            f"value in column {column!r}, such as "
            f"{', '.join(missing[:5])}"
        )
    numbers = np.array(values, dtype=np.float64)
    if context["task"] == "regression":
        return numbers
    threshold = float(context["active_above"])
    labels = (numbers > threshold).astype(np.float64)
    if len(set(labels.tolist())) < 2:
        raise InvalidInputError(
            f"The training threshold of {threshold} puts every compound here in one class, so "
            "there is nothing to score."
        )
    return labels


class CompoundActivityValidationEngine:
    kind: ClassVar[str] = "compound_activity_validation"
    modality: ClassVar[Modality] = Modality.COMPOUND
    config_type: ClassVar[type[EngineConfig]] = ActivityValidationConfig
    result_type: ClassVar[type[BaseModel]] = ActivityValidationResult

    def run(self, config: ActivityValidationConfig, inputs: EngineInputs) -> EngineOutput:
        model = inputs.model
        if model is None:
            raise InvalidInputError("External validation needs a trained model")
        context = model.context
        if inputs.manifest.dataset_id == context["dataset_id"]:
            raise InvalidInputError("The model was trained on this dataset; use an independent one")

        inputs.report_stage("loading")
        reading: list[str] = []
        compounds = load_compounds(inputs.manifest, inputs.files, reading)
        standardised = as_standardised(compounds)
        column = config.activity_column or context["activity_column"]
        labels = _activity_values(standardised, column, context)

        inputs.report_stage("evaluating")
        features, names = featurise(
            standardised,
            fingerprints=context["uses_fingerprints"],
            descriptors=context["uses_descriptors"],
        )
        if names != list(context["features"]):
            raise InvalidInputError(
                "The features built here do not match the ones the model was fitted on"
            )
        settings = ActivityConfig(
            activity_column=column,
            task=context["task"],
            active_above=context.get("active_above"),
            use_fingerprints=context["uses_fingerprints"],
            use_descriptors=context["uses_descriptors"],
        )
        predicted = predict(model.estimator, features, settings)
        external = score_predictions(labels, predicted, settings)
        if external is None:
            # The one-class refusal above normally catches this first.
            raise InvalidInputError(
                "Every compound here falls on one side of the training threshold, so no auroc can "
                "be taken on this set"
            )

        groups = scaffold_groups(standardised)
        domain, similarity = self._domain(standardised, context)
        warnings = reading + _warnings(model, external, domain, context)
        shared = _shared_scaffolds(groups.tolist(), context)
        if shared:
            warnings.append(
                f"{shared} of the scaffolds here also appear in the training set, so part of this "
                "set is not independent chemistry."
            )
        return EngineOutput(
            ActivityValidationResult(
                model_id=config.model_id,
                model_name=model.name,
                training_dataset=str(context["dataset_id"]),
                task=context["task"],
                metric=str(model.metrics["metric"]),
                internal_score=float(model.metrics["mean"]),
                external_score=external,
                compound_count=len(standardised),
                scaffold_count=len(set(groups.tolist())),
                shared_scaffolds=shared,
                domain=domain,
                predictions=prediction_rows(
                    standardised, labels, predicted, similarity, domain.threshold
                ),
                extra_metrics=_metrics(labels, predicted, settings),
                methods=[
                    "Structures standardised as in training: largest fragment, neutralised, "
                    "canonical tautomer",
                    f"Features rebuilt in the training order: {len(names)} columns",
                    "No refitting: the stored model is applied as it was fitted",
                    "Applicability domain: Tanimoto similarity to the nearest training compound",
                ],
                warnings=warnings,
                limitations=LIMITATIONS,
            )
        )

    @staticmethod
    def _domain(
        compounds: Sequence[Compound], context: Mapping[str, Any]
    ) -> tuple[DomainSummary, NDArray[np.float64]]:
        """Also returns the similarities, which the figure colours by."""
        settings = context.get("applicability_domain") or {}
        threshold = float(settings.get("inside_above", 0.4))
        training = settings.get("training_smiles")
        if not training:
            return (
                DomainSummary(
                    threshold=threshold,
                    median_similarity=None,
                    lowest_similarity=None,
                    inside_count=0,
                    outside_count=len(compounds),
                ),
                np.full(len(compounds), np.nan, dtype=np.float64),
            )
        reference = [chem.fingerprint(chem.parse(item)) for item in training]
        similarity = nearest_similarity(fingerprints(compounds), reference)
        return (
            DomainSummary(
                threshold=threshold,
                median_similarity=float(np.median(similarity)),
                lowest_similarity=float(np.min(similarity)),
                inside_count=int(np.sum(similarity >= threshold)),
                outside_count=int(np.sum(similarity < threshold)),
            ),
            np.asarray(similarity, dtype=np.float64),
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = ActivityValidationResult.model_validate(result)
        lines = [
            "# Compound activity: independent set",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Result",
            "",
            *bullets(
                [
                    f"Model `{escape(parsed.model_name)}`, trained on "
                    f"`{escape(parsed.training_dataset)}`",
                    f"{parsed.metric} here: {number(parsed.external_score, 3)}, against "
                    f"{number(parsed.internal_score, 3)} across the training set's own folds",
                    f"{parsed.compound_count} compounds over {parsed.scaffold_count} scaffolds, "
                    f"{parsed.shared_scaffolds} of them shared with the training set",
                ]
            ),
            "## Other metrics",
            "",
            *table(
                ["Metric", "Value"],
                [[name, number(value, 3)] for name, value in sorted(parsed.extra_metrics.items())],
            ),
            "## Applicability domain",
            "",
            *bullets(_domain_lines(parsed.domain)),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)


def _metrics(labels: Any, predicted: Any, settings: ActivityConfig) -> dict[str, float]:  # noqa: ANN401
    return pooled_metrics(
        Evaluation(
            folds=[],
            predictions=np.asarray(predicted, dtype=np.float64),
            truth=np.asarray(labels, dtype=np.float64),
            nearest_similarity=np.zeros(len(labels), dtype=np.float64),
        ),
        settings,
    )


def _domain_lines(domain: DomainSummary) -> list[str]:
    """Nothing to say where the model kept no structures to measure against."""
    if domain.median_similarity is None:
        return [
            "Not measured: the model carries no training structures, so how far this set sits "
            "from the chemistry it was fitted on cannot be worked out here"
        ]
    return [
        f"{domain.inside_count} compounds at or above a Tanimoto similarity of "
        f"{domain.threshold} to a training compound, {domain.outside_count} below it",
        f"Median similarity to the nearest training compound: "
        f"{number(domain.median_similarity, 3)}",
    ]


def _shared_scaffolds(groups: Sequence[str], context: Mapping[str, Any]) -> int:
    """0 if the model didn't store its training structures."""
    training = (context.get("applicability_domain") or {}).get("training_smiles")
    if not training:
        return 0
    known = {chem.murcko_scaffold(chem.parse(item)) for item in training}
    return len({group for group in groups if group in known})


def _warnings(
    model: Any,  # noqa: ANN401
    external: float,
    domain: DomainSummary,
    context: Mapping[str, Any],
) -> list[str]:
    warnings = []
    internal = float(model.metrics["mean"])
    if internal - external > _LARGE_DROP:
        warnings.append(
            f"The score fell from {number(internal, 3)} on the training set's own folds to "
            f"{number(external, 3)} here, which is the usual outcome when a model is asked about "
            "another assay or another chemistry."
        )
    if not (context.get("applicability_domain") or {}).get("training_smiles"):
        warnings.append(
            "The model does not carry its training structures, so how far this set is from them "
            "could not be measured here."
        )
    elif domain.inside_count == 0:
        warnings.append(
            "No compound here has a training neighbour above the threshold, so every prediction "
            "scored above is extrapolation."
        )
    return warnings
