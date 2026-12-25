"""The compound engine."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar

from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound, load_compounds
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.clustering import average_linkage, butina, single_linkage
from nexus.engines.compounds.analysis import (
    FINGERPRINT,
    describe,
    distance_matrix,
    neighbours,
    scaffolds,
)
from nexus.engines.compounds.schemas import (
    CatalogueCount,
    ClusterMerge,
    CompoundConfig,
    CompoundDescriptors,
    CompoundResult,
    PropertySummary,
    StandardisationSummary,
)
from nexus.engines.ordination import MAXIMUM_POINTS, similarity_map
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

_REPORTED_ROWS = 50
_LIPINSKI_ALLOWED = 1
_SUMMARISED = (
    "molecular_weight",
    "log_p",
    "polar_surface_area",
    "hydrogen_bond_donors",
    "hydrogen_bond_acceptors",
    "rotatable_bonds",
    "aromatic_rings",
    "fraction_sp3",
    "drug_likeness",
)
_CATALOGUE_MEANING = {
    "PAINS": "These substructures often interfere with an assay rather than binding a target.",
    "BRENK": "These fragments make a poor starting point for a lead, being reactive or unstable.",
    "NIH": "These groups are reactive or otherwise unwanted in a screening collection.",
    "ZINC": "A supplier would not sell these, mostly for being reactive. It is a purchasing "
    "policy rather than a statement about the chemistry.",
    "CHEMBL_Glaxo": "Glaxo's own hard filters for a screening collection.",
    "CHEMBL_Inpharmatica": "Inpharmatica's screening filters, which are broad: they flag about "
    "two in five of an ordinary library.",
    "CHEMBL_LINT": "Pfizer's LINT filters for a screening collection.",
    "CHEMBL_MLSMR": "The NIH repository's filters, the broadest of these: they flag about two "
    "in three of an ordinary library.",
    "CHEMBL_SureChEMBL": "The filters SureChEMBL applies to patent chemistry.",
}
_DEFAULT_CATALOGUES = ("PAINS", "BRENK", "NIH")
LIMITATIONS = [
    "Every number here is computed from the structure as drawn. Nothing was measured, and no "
    "compound here was tested in any assay.",
    "logP, polar surface area and QED are estimates fitted to past compounds. They are a rough "
    "guide to behaviour, not a prediction of it.",
    "Lipinski's and Veber's rules describe tendencies among oral drugs. Many approved drugs "
    "break them, and passing them is not evidence that a compound is active, safe or absorbed.",
    "A structural alert flags a substructure that a published catalogue warns about, and the "
    "three catalogues warn about different things: PAINS about interference with assays, BRENK "
    "about fragments that make a poor starting point, NIH about reactive or otherwise unwanted "
    "groups in a screening collection. None of them is a statement about toxicity or safety, a "
    "compound without alerts can still behave badly, and approved drugs carry alerts: aspirin "
    "raises one from BRENK.",
    "Tanimoto similarity depends on the fingerprint. Two compounds similar by this measure can "
    "behave differently, and a small change at the wrong place can remove all activity.",
    "A tree is built from one measure of similarity and one way of joining groups. Another "
    "fingerprint or another linkage gives another tree over the same compounds, and the height "
    "at which a cluster was joined is a property of the tree rather than of the chemistry.",
    "A cluster groups fingerprint similarities, not behaviour. Butina keeps every member a "
    "neighbour of its cluster's centre; single linkage lets a chain of neighbours join compounds "
    "that are not similar to each other. The methods say which was used.",
    "Standardisation reconciles salts, formal charges and tautomers. It does not fix a wrong "
    "structure, and it discards counter-ions, which matter for solubility and formulation.",
    "Stereochemistry is kept as drawn and is not checked. Whether a compound can be made is not "
    "considered anywhere here.",
    "Nothing here is evidence of a therapeutic effect in any organism.",
]


def _standardise(compounds: Sequence[Compound]) -> tuple[list[Compound], StandardisationSummary]:
    groups: dict[str, list[str]] = {}
    for item in compounds:
        groups.setdefault(item.standard.skeleton, []).append(item.identifier)
    merged = ["; ".join(names) for names in groups.values() if len(names) > 1]
    summary = StandardisationSummary(
        applied=True,
        changed=sum(1 for item in compounds if item.standard.changed),
        desalted=sum(1 for item in compounds if item.standard.desalted),
        neutralised=sum(1 for item in compounds if item.standard.neutralised),
        retautomerised=sum(1 for item in compounds if item.standard.retautomerised),
        tautomers_skipped=sum(1 for item in compounds if item.standard.tautomers_skipped),
        merged_groups=sorted(merged),
    )
    standardised = [
        replace(item, molecule=item.standard.molecule, canonical_smiles=item.standard.smiles)
        for item in compounds
    ]
    return standardised, summary


def _standardisation_lines(summary: StandardisationSummary) -> list[str]:
    if not summary.applied:
        return ["Structures were profiled exactly as supplied: no standardisation was applied."]
    lines = [
        f"{summary.changed} of the structures changed: {summary.desalted} had fragments removed, "
        f"{summary.neutralised} were neutralised, {summary.retautomerised} were moved to their "
        "canonical tautomer.",
    ]
    if summary.tautomers_skipped:
        lines.append(
            f"{summary.tautomers_skipped} were too large for tautomer canonicalisation and were "
            "left as drawn."
        )
    if summary.merged_groups:
        lines.append(
            f"{many(len(summary.merged_groups), 'group')} "
            f"{agree(len(summary.merged_groups), 'is', 'are')} the same compound once "
            "standardised: " + escape("; ".join(summary.merged_groups[:10]))
        )
    else:
        lines.append("No two compounds became the same structure.")
    return lines


def _summary(name: str, descriptors: Sequence[CompoundDescriptors]) -> PropertySummary:
    values = [float(getattr(item, name)) for item in descriptors]
    return PropertySummary(
        name=name, mean=sum(values) / len(values), minimum=min(values), maximum=max(values)
    )


class CompoundEngine:
    kind: ClassVar[str] = "compound_profile"
    modality: ClassVar[Modality] = Modality.COMPOUND
    config_type: ClassVar[type[EngineConfig]] = CompoundConfig
    result_type: ClassVar[type[BaseModel]] = CompoundResult

    def run(self, config: CompoundConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        compounds = load_compounds(inputs.manifest, inputs.files, reading)
        pairs = len(compounds) * (len(compounds) - 1) // 2
        if pairs > config.max_pairs:
            raise InvalidInputError(
                f"Comparing all pairs needs {pairs} comparisons, above the limit of "
                f"{config.max_pairs}. Use fewer compounds or raise max_pairs."
            )

        if config.standardise:
            inputs.report_stage("standardising")
            compounds, standardisation = _standardise(compounds)
        else:
            standardisation = StandardisationSummary(applied=False)

        inputs.report_stage("descriptors")
        descriptors = [describe(compound, config.alert_catalogues) for compound in compounds]

        inputs.report_stage("scaffolds")
        groups = scaffolds(compounds)

        inputs.report_stage("similarity")
        similar, compared = neighbours(compounds, config.similarity_threshold)
        names = [item.compound_id for item in descriptors]
        hierarchy = None
        clustering = config.clustering
        if config.clustering == "average_linkage":
            if len(compounds) > config.max_hierarchy_compounds:
                clustering = "butina"
            else:
                hierarchy = average_linkage(
                    distance_matrix(compounds), names, 1.0 - config.similarity_threshold
                )
        if hierarchy is not None:
            grouped = [list(members) for members in hierarchy.groups]
        else:
            group_by = butina if clustering == "butina" else single_linkage
            grouped = group_by(((pair.first, pair.second) for pair in similar), names)
        clusters = grouped

        heights: list[float] = []
        if hierarchy is not None:
            # The distance at which a cluster's last two parts were joined, which is how far
            # apart its members are at worst under average linkage.
            joined = {frozenset(member for member in group): 0.0 for group in hierarchy.groups}
            members: dict[str, set[str]] = {name: {name} for name in names}
            for merge in hierarchy.merges:
                combined = members[merge.left] | members[merge.right]
                members[f"@{len(members) - len(names)}"] = combined
                key = frozenset(combined)
                if key in joined:
                    joined[key] = merge.distance
            heights = [joined[frozenset(group)] for group in hierarchy.groups]

        inputs.report_stage("map")
        of_cluster = {
            name: f"Cluster {number}" if len(group) > 1 else "No neighbour"
            for number, group in enumerate(clusters, start=1)
            for name in group
        }
        placed = (
            similarity_map(
                names,
                distance_matrix(compounds),
                distance="One minus the Tanimoto similarity of their Morgan fingerprints",
                labels=of_cluster,
                label_name="Cluster",
            )
            if len(compounds) <= MAXIMUM_POINTS
            else None
        )

        alerted = [item for item in descriptors if item.alerts]
        by_catalogue = [
            CatalogueCount(
                catalogue=catalogue,
                compounds=sum(
                    any(alert.catalogue == catalogue for alert in item.alerts)
                    for item in descriptors
                ),
                alerts=len(
                    {
                        alert.name
                        for item in descriptors
                        for alert in item.alerts
                        if alert.catalogue == catalogue
                    }
                ),
            )
            for catalogue in config.alert_catalogues
        ]
        warnings = list(reading)
        for count in by_catalogue:
            if count.compounds:
                warnings.append(
                    f"{count.catalogue} alerts on {count.compounds} of {len(compounds)} compounds, "
                    f"from {count.alerts} of its filters. {_CATALOGUE_MEANING[count.catalogue]}"
                )
        chosen_decks = [name for name in config.alert_catalogues if name not in _DEFAULT_CATALOGUES]
        if chosen_decks:
            warnings.append(
                "This run applied "
                + " and ".join(chosen_decks)
                + ", which are the screening or purchasing rules of one organisation each. "
                "Measured on 2,000 compounds of the NCI collection, catalogues of that kind "
                "flag between a tenth and two thirds of the library on their own, so an alert "
                "from one is that organisation's policy and not a fault in the compound."
            )
        if standardisation.merged_groups:
            warnings.append(
                f"{len(standardisation.merged_groups)} groups of compounds are the same structure "
                "once salts, charges and tautomers are reconciled."
            )
        if standardisation.tautomers_skipped:
            warnings.append(
                f"{many(standardisation.tautomers_skipped, 'compound')} "
                f"{agree(standardisation.tautomers_skipped, 'was', 'were')} too large for "
                "tautomer "
                "canonicalisation and were profiled as drawn."
            )
        singletons = sum(1 for group in clusters if len(group) == 1)
        if singletons:
            warnings.append(
                f"{singletons} of {many(len(compounds), 'compound')} "
                f"{agree(singletons, 'has', 'have')} no neighbour at a Tanimoto "
                f"similarity of {config.similarity_threshold}."
            )
        return EngineOutput(
            CompoundResult(
                compound_count=len(compounds),
                standardisation=standardisation,
                compared_pairs=compared,
                descriptors=descriptors,
                properties=[_summary(name, descriptors) for name in _SUMMARISED],
                lipinski_passing=sum(
                    1 for item in descriptors if item.lipinski_violations <= _LIPINSKI_ALLOWED
                ),
                alerted_compounds=len(alerted),
                alerts_by_catalogue=by_catalogue,
                scaffolds=groups,
                neighbours=similar[: config.report_neighbours],
                neighbour_count=len(similar),
                clusters=["; ".join(group) for group in clusters],
                clustering=clustering,
                cluster_heights=heights,
                similarity_map=placed,
                merges=[
                    ClusterMerge(
                        left=merge.left, right=merge.right, distance=merge.distance, size=merge.size
                    )
                    for merge in (hierarchy.merges if hierarchy is not None else ())
                ],
                tree=hierarchy.newick() if hierarchy is not None else "",
                cut_height=hierarchy.height if hierarchy is not None else 0.0,
                methods=[
                    (
                        "Standardisation: largest fragment, formal charges neutralised and the "
                        "canonical tautomer chosen (RDKit MolStandardize)"
                        if config.standardise
                        else "Standardisation: none, structures profiled exactly as supplied"
                    ),
                    "Descriptors: RDKit (molecular weight, Wildman-Crippen logP, Ertl polar "
                    "surface area, hydrogen bond donors and acceptors, rotatable bonds, rings, "
                    "fraction of saturated carbons, Bickerton QED)",
                    f"Rules: Lipinski's rule of five, at most {_LIPINSKI_ALLOWED} violation, and "
                    "Veber's rotatable bond and polar surface area limits",
                    "Structural alerts: RDKit's "
                    + " and ".join(config.alert_catalogues)
                    + (" catalogues" if len(config.alert_catalogues) > 1 else " catalogue"),
                    f"Similarity: {FINGERPRINT} fingerprints compared by Tanimoto coefficient, "
                    f"neighbours at {config.similarity_threshold} and above",
                    "Scaffolds: Bemis-Murcko framework of each compound",
                    "Clusters: Taylor-Butina grouping around the most connected compounds, so "
                    "every member is a neighbour of its cluster's centre"
                    if clustering == "butina"
                    else "Clusters: average linkage over one minus the Tanimoto similarity of "
                    f"every pair, cut at {1.0 - config.similarity_threshold:.2f}"
                    if clustering == "average_linkage"
                    else "Clusters: single linkage over the neighbour pairs, so a chain of "
                    "neighbours forms one cluster",
                ],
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
        parsed = CompoundResult.model_validate(result)
        shown = sorted(parsed.descriptors, key=lambda item: -item.drug_likeness)[:_REPORTED_ROWS]
        lines = [
            "# Compound report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Set",
            "",
            *bullets(
                [
                    f"{many(parsed.compound_count, 'compound')}, "
                    f"{many(parsed.compared_pairs, 'pair')} compared",
                    f"{parsed.lipinski_passing} "
                    f"{agree(parsed.lipinski_passing, 'passes', 'pass')} Lipinski's rule of five "
                    f"with at most {many(_LIPINSKI_ALLOWED, 'violation')}",
                    f"{parsed.alerted_compounds} with at least one structural alert"
                    + (
                        " ("
                        + ", ".join(
                            f"{count.catalogue} {count.compounds}"
                            for count in parsed.alerts_by_catalogue
                        )
                        + ")"
                        if parsed.alerts_by_catalogue
                        else ""
                    ),
                    f"{many(len(parsed.scaffolds), 'distinct Bemis-Murcko scaffold')}",
                    f"{many(len(parsed.clusters), 'similarity cluster')}",
                ]
            ),
            "## Standardisation",
            "",
            *bullets(_standardisation_lines(parsed.standardisation)),
            "## Property ranges",
            "",
            *table(
                ["Property", "Mean", "Lowest", "Highest"],
                [
                    [
                        item.name,
                        number(item.mean, 2),
                        number(item.minimum, 2),
                        number(item.maximum, 2),
                    ]
                    for item in parsed.properties
                ],
            ),
            "## Compounds",
            "",
            f"Sorted by estimated drug-likeness; at most {_REPORTED_ROWS} rows are shown.",
            "",
            *table(
                [
                    "Compound",
                    "SMILES",
                    "Mass",
                    "logP",
                    "TPSA",
                    "QED",
                    "Lipinski",
                    "Veber",
                    "Alerts",
                ],
                [
                    [
                        escape(item.compound_id),
                        f"`{escape(item.canonical_smiles)}`",
                        number(item.molecular_weight, 1),
                        number(item.log_p, 2),
                        number(item.polar_surface_area, 1),
                        number(item.drug_likeness, 2),
                        f"{item.lipinski_violations} violations",
                        "yes" if item.passes_veber else "no",
                        escape(
                            ", ".join(f"{alert.name} ({alert.catalogue})" for alert in item.alerts)
                        )
                        or "none",
                    ]
                    for item in shown
                ],
            ),
            "## Scaffolds",
            "",
            *table(
                ["Scaffold", "Compounds", "Members"],
                [
                    [
                        f"`{escape(group.scaffold)}`" if group.scaffold else "(no ring system)",
                        str(group.compound_count),
                        escape(", ".join(group.members[:10])),
                    ]
                    for group in parsed.scaffolds[:_REPORTED_ROWS]
                ],
            ),
            *(
                [
                    "## How far apart the clusters are",
                    "",
                    "Average linkage over every pair. A cluster's height is the distance at which "
                    "its last two parts were joined, so a cluster at 0.2 holds compounds that "
                    "resemble each other more closely than one at 0.4, which a list of clusters "
                    "alone cannot say.",
                    "",
                    *table(
                        ["Cluster", "Compounds", "Joined at", "Average Tanimoto"],
                        [
                            [
                                escape(group.split("; ")[0])
                                + (" and others" if "; " in group else ""),
                                str(len(group.split("; "))),
                                number(height, 3),
                                number(1.0 - height, 3),
                            ]
                            for group, height in zip(
                                parsed.clusters[:_REPORTED_ROWS],
                                parsed.cluster_heights[:_REPORTED_ROWS],
                                strict=False,
                            )
                        ],
                    ),
                    "The whole tree, in Newick notation, which a phylogenetics viewer will draw. "
                    "A node sits at half the distance of its join, so the path between two leaves "
                    "is the distance between them.",
                    "",
                    "```",
                    parsed.tree,
                    "```",
                    "",
                ]
                if parsed.merges
                else []
            ),
            "## Closest pairs",
            "",
            f"{many(parsed.neighbour_count, 'pair')} of compounds are at or above the "
            f"similarity threshold, out of {parsed.compared_pairs} compared"
            + (
                f", the {len(parsed.neighbours)} closest of them in the run's results and at most "
                f"{_REPORTED_ROWS} below."
                if len(parsed.neighbours) < parsed.neighbour_count
                else f"; at most {_REPORTED_ROWS} are shown below."
            ),
            "",
            *table(
                ["First", "Second", "Tanimoto", "Same scaffold"],
                [
                    [
                        escape(pair.first),
                        escape(pair.second),
                        number(pair.tanimoto, 3),
                        "yes" if pair.same_scaffold else "no",
                    ]
                    for pair in parsed.neighbours[:_REPORTED_ROWS]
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
