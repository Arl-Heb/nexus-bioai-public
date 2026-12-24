"""Pull the genes, taxa, terms and so on out of a result, so runs can be linked.

Ids are matched exactly: a probe and its gene symbol won't link. Only reported findings are indexed,
not everything that was tested.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from nexus.datasets.features import MULTIPLE

EntityKind = Literal["gene", "taxon", "compound", "scaffold", "protein", "term"]
"""What a named thing is. Two entries link only when their kind and their identifier agree:
a compound and a gene that happen to share a string are not the same thing."""

MATCHED_ON = "identifier as the dataset carries it"
"""How entries are matched. Written into every row so a reader can see what a link rests on,
and so a future looser match can be told apart from this one."""

MATCHED_THROUGH_ANNOTATION = "gene the dataset's own annotation gives for the feature"
"""The one looser match there is: a probe-level run also indexes the gene its platform's
annotation names, so it can meet a run that worked in genes. The row says so, because the
annotation is a third party's opinion and the probe identifier is not."""

SIGNIFICANT = 0.05
LABEL_LIMIT = 200
PER_RUN_LIMIT = 500
"""Entities kept from one run. A run that names more than this has named a table, not a
finding, and the ones kept are those it ranked highest."""


@dataclass(frozen=True)
class ExtractedEntity:
    entity_id: str
    kind: EntityKind
    label: str
    role: str
    """How it appeared in this run, in the engine's own terms: a significant feature, a
    candidate, a cluster's scaffold, a rising term."""
    rank: int
    """Where it stood in the run's own ordering, from one. Used to decide what to keep."""


def entities_in(kind: str, result: Mapping[str, Any]) -> list[ExtractedEntity]:
    """Everything the result of a run of this kind named, best first."""
    reader = _READERS.get(kind)
    if reader is None:
        return []
    seen: dict[tuple[str, str], ExtractedEntity] = {}
    for entity in reader(result):
        key = (entity.kind, entity.entity_id)
        if key not in seen:
            seen[key] = entity
    return sorted(seen.values(), key=lambda item: item.rank)[:PER_RUN_LIMIT]


def genes_behind(
    found: Sequence[ExtractedEntity], annotation: Mapping[str, str]
) -> list[ExtractedEntity]:
    """The genes a probe-level run's features stand for, as extra entries beside them.

    A probe matching several genes gives one entry each; the run named the probe, and which of
    its genes carries the signal is not something this can know.
    """
    extra: dict[tuple[str, str], ExtractedEntity] = {}
    already = {(entity.kind, entity.entity_id) for entity in found}
    for entity in found:
        if entity.kind != "gene":
            continue
        named = annotation.get(entity.entity_id, "")
        for gene in (part.strip() for part in named.split(MULTIPLE)):
            key = ("gene", gene)
            if not gene or key in already or key in extra:
                continue
            extra[key] = ExtractedEntity(
                entity_id=gene,
                kind="gene",
                label=gene,
                role=f"{entity.role}, measured as {entity.entity_id}",
                rank=entity.rank,
            )
    return sorted(extra.values(), key=lambda item: item.rank)


def _rows(result: Mapping[str, Any], *path: str) -> Sequence[Mapping[str, Any]]:
    """Empty if the run didn't produce it."""
    found: Any = result
    for step in path:
        if not isinstance(found, Mapping):
            return []
        found = found.get(step)
    return [row for row in found if isinstance(row, Mapping)] if isinstance(found, list) else []


def _text(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    return str(value).strip()[:LABEL_LIMIT] if value is not None else ""


def _biomarkers(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "differential", "features"), start=1):
        identifier = _text(row, "feature_id")
        quietly = row.get("q_value")
        if not identifier or not isinstance(quietly, (int, float)) or quietly >= SIGNIFICANT:
            continue
        yield ExtractedEntity(
            entity_id=identifier,
            kind="gene",
            label=identifier,
            role="differs between the groups",
            rank=index,
        )
    for index, row in enumerate(_rows(result, "candidates"), start=1):
        identifier = _text(row, "feature_id")
        if identifier:
            yield ExtractedEntity(
                entity_id=identifier,
                kind="gene",
                label=identifier,
                role="candidate the model kept",
                rank=index,
            )


def _survival(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "features"), start=1):
        identifier = _text(row, "name")
        quietly = row.get("q_value")
        if not identifier or not isinstance(quietly, (int, float)) or quietly >= SIGNIFICANT:
            continue
        yield ExtractedEntity(
            entity_id=identifier,
            kind="gene",
            label=identifier,
            role="associated with the time to the event",
            rank=index,
        )


def _microbiome(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "differences"), start=1):
        identifier = _text(row, "taxon_id")
        quietly = row.get("q_value")
        if not identifier or not isinstance(quietly, (int, float)) or quietly >= SIGNIFICANT:
            continue
        yield ExtractedEntity(
            entity_id=identifier,
            kind="taxon",
            label=identifier,
            role="differs between the groups",
            rank=index,
        )


def _compounds(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "descriptors"), start=1):
        identifier = _text(row, "compound_id")
        if identifier:
            yield ExtractedEntity(
                entity_id=identifier,
                kind="compound",
                label=identifier,
                role="profiled here",
                rank=index,
            )
    for index, row in enumerate(_rows(result, "scaffolds"), start=1):
        scaffold = _text(row, "scaffold")
        if scaffold:
            yield ExtractedEntity(
                entity_id=scaffold,
                kind="scaffold",
                label=scaffold,
                role=f"skeleton shared by {row.get('compound_count', 0)} of these compounds",
                rank=index,
            )


def _activity(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "predictions"), start=1):
        identifier = _text(row, "compound_id")
        if identifier:
            yield ExtractedEntity(
                entity_id=identifier,
                kind="compound",
                label=identifier,
                role="activity predicted for it",
                rank=index,
            )


def _proteins(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "descriptors"), start=1):
        identifier = _text(row, "identifier")
        if identifier:
            yield ExtractedEntity(
                entity_id=identifier,
                kind="protein",
                label=_text(row, "description") or identifier,
                role="described here",
                rank=index,
            )


def _protein_search(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "hits"), start=1):
        for field, role in (("query", "searched with"), ("target", "matched in the reference")):
            identifier = _text(row, field)
            if identifier:
                yield ExtractedEntity(
                    entity_id=identifier,
                    kind="protein",
                    label=_text(row, "target_description") if field == "target" else identifier,
                    role=role,
                    rank=index,
                )


def _structures(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "chains"), start=1):
        # A chain is named by its structure and the chain inside it, because chain A of one
        # entry and chain A of another are different molecules.
        structure = _text(row, "structure")
        chain = _text(row, "chain")
        if structure:
            yield ExtractedEntity(
                entity_id=f"{structure}:{chain}" if chain else structure,
                kind="protein",
                label=_text(row, "name") or structure,
                role="a chain compared here",
                rank=index,
            )


def _literature(result: Mapping[str, Any]) -> Iterator[ExtractedEntity]:
    for index, row in enumerate(_rows(result, "rising_terms"), start=1):
        term = _text(row, "term")
        if term:
            yield ExtractedEntity(
                entity_id=term.casefold(),
                kind="term",
                label=term,
                role="rising in the literature",
                rank=index,
            )
    for index, row in enumerate(_rows(result, "terms"), start=1):
        term = _text(row, "term")
        if term:
            yield ExtractedEntity(
                entity_id=term.casefold(),
                kind="term",
                label=term,
                role="common in the literature",
                rank=index + 1000,
            )


_READERS = {
    "biomarker_discovery": _biomarkers,
    "biomarker_external_validation": _biomarkers,
    "survival_analysis": _survival,
    "microbiome_profile": _microbiome,
    "compound_profile": _compounds,
    "compound_activity": _activity,
    "compound_activity_validation": _activity,
    "protein_sequence_analysis": _proteins,
    "protein_database_search": _protein_search,
    "protein_structure_comparison": _structures,
    "literature_profile": _literature,
}
"""The engines that name things. Image morphometry is absent on purpose: an object in an
image has no identity outside the image it was found in, so there is nothing to match."""
