"""The structure comparison engine."""

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel

from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.datasets.structures import MIN_CHAIN_RESIDUES, StructureChain, load_structures
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.clustering import ClusterLinkage, pairs_within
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
from nexus.engines.structures.analysis import cluster, compare_all, describe
from nexus.engines.structures.schemas import StructureConfig, StructureResult

_REPORTED_ROWS = 50
# The TM-score threshold was calibrated on whole domains. Below about this length a match
# over part of a chain reaches it between folds that are not related.
_SHORT_CHAIN = 80
# What max_rmsd is when nobody has touched it, so a run can say the setting reached nothing.
_DEFAULT_RMSD = float(StructureConfig.model_fields["max_rmsd"].default)
# How far the inferred helix fraction may sit from the stated one, on average, before the
# inference is worth a warning of its own.
_HELIX_DISAGREEMENT = 0.2
LIMITATIONS = [
    "Only alpha carbons are compared. Side chains, hydrogen bonds and ligands are ignored.",
    "RMSD depends on how much of the chain is paired. A low value over a short segment says "
    "less than a slightly higher one over a whole chain. The TM-score is normalised by a "
    "chain's length for that reason, and both normalisations are reported.",
    "The same-fold threshold is a convention, not a measurement. Pairs near it should be "
    "inspected rather than trusted.",
    "Unresolved residues are simply absent, so a model with long missing loops is compared over "
    "what remains, and the coverage is reported for that reason.",
    "Strand pairing is judged inside one chain and from alpha carbons alone: residues facing "
    "each other across a sheet, several in a row and in order. A strand pairing with one in "
    "another chain reads as unpaired here, and the rule was measured on generated chains, not "
    "on deposited ones.",
    "The stated helices and strands are read from the file and not checked against the "
    "coordinates. Entries are assigned by different programs and different versions of them, so "
    "two files can disagree about the same fold, and a predicted model usually states nothing.",
    "Clusters use single linkage, so a chain that resembles two different folds can join them.",
]
SEQUENCE_LIMITATION = (
    "Residues are paired by sequence alignment, so two chains that fold alike but have "
    "unrelated sequences will not be superposed well. This run cannot find that kind of "
    "similarity; set the pairing to 'structure' for that."
)
STRUCTURE_LIMITATIONS = [
    "The pairing is searched for, not solved exactly: gapless threadings and the sequence "
    "alignment are the starting points, each is refined until it stops moving, and the best "
    "is kept. A better pairing may exist and not be found, so a low score is weaker evidence "
    "of a different fold than a high score is of the same one.",
    "The pairing keeps the order of both chains, so two chains built of the same pieces in a "
    "different order, as a circular permutation is, cannot be matched. Where the search for "
    "one is asked for, it is only run on a pair whose ordered alignment failed or left a tenth "
    "of the shorter chain out; a permutation that an ordered alignment matches end to end "
    "would go unnoticed, and nothing here looks for the linker a real permutant carries.",
]


class ProteinStructureEngine:
    kind: ClassVar[str] = "protein_structure_comparison"
    modality: ClassVar[Modality] = Modality.STRUCTURE
    config_type: ClassVar[type[EngineConfig]] = StructureConfig
    result_type: ClassVar[type[BaseModel]] = StructureResult

    def run(self, config: StructureConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        chains = load_structures(inputs.manifest, inputs.files, reading)
        usable = [chain for chain in chains if len(chain) >= MIN_CHAIN_RESIDUES]
        inputs.report_stage("descriptors")
        # A strand's partner is often in a sibling chain, so each chain is described with the
        # others of its own structure beside it.
        siblings: dict[str, list[StructureChain]] = {}
        for chain in usable:
            siblings.setdefault(chain.structure, []).append(chain)
        descriptions = [
            describe(
                chain,
                [other for other in siblings[chain.structure] if other.chain != chain.chain],
            )
            for chain in usable
        ]
        inputs.report_stage("superposition")
        comparison = compare_all(usable, config)
        pairs, compared = comparison.pairs, comparison.compared
        names = [chain.name for chain in usable]
        warnings = list(reading)
        if len(usable) < len(chains):
            warnings.append(
                f"{len(chains) - len(usable)} chains are shorter than {MIN_CHAIN_RESIDUES} "
                "residues and were left out."
            )
        stated = [
            item
            for item in descriptions
            if item.stated_helix_fraction is not None and item.helix_fraction is not None
        ]
        if not stated:
            warnings.append(
                "No file states where its helices and strands are, so the helix fraction is "
                "inferred from the distance between a residue and the fourth one after it, "
                "which cannot tell a strand from a coil."
            )
        elif len(stated) < len(descriptions):
            warnings.append(
                f"{len(descriptions) - len(stated)} of {len(descriptions)} chains state nothing "
                "about their helices and strands, so their fractions are inferred instead and "
                "are not comparable with the stated ones."
            )
        if stated:
            gap = sum(
                abs((item.stated_helix_fraction or 0.0) - (item.helix_fraction or 0.0))
                for item in stated
            ) / len(stated)
            if gap > _HELIX_DISAGREEMENT:
                warnings.append(
                    f"The inferred helix fraction sits {gap:.0%} away from the stated one on "
                    f"average over {len(stated)} chains. The stated figure is the one to use; "
                    "the inference is a fallback for files that state nothing."
                )
        unconfirmed = [
            (item.name, element) for item in descriptions for element in item.unconfirmed_helices
        ]
        if unconfirmed:
            worst = min(unconfirmed, key=lambda pair: pair[1].confirmed_fraction)
            warnings.append(
                f"{len(unconfirmed)} helices are stated in files whose own coordinates do not "
                f"show them, the weakest being residues {worst[1].first_residue}-"
                f"{worst[1].last_residue} of {worst[0]}, where "
                f"{worst[1].confirmed_fraction:.0%} of the residues sit in a helical span. "
                "Both come from the same file, so one of the two is wrong about that stretch."
            )
        lone_strands = [
            (item.name, element) for item in descriptions for element in item.unpaired_strands
        ]
        if lone_strands:
            longest = max(lone_strands, key=lambda pair: pair[1].residues)
            warnings.append(
                f"{many(len(lone_strands), 'stated strand')} "
                f"{agree(len(lone_strands), 'pairs', 'pair')} with no other strand of their own "
                f"structure, their own chain and its siblings both, the longest being residues "
                f"{longest[1].first_residue}-{longest[1].last_residue} of {longest[0]}, "
                f"{longest[1].residues} residues. A sheet can still be completed by a chain this "
                "dataset does not hold, so this is a stretch to look at rather than a fault in "
                "the file."
            )
        across = sum(item.strands_paired_across_chains for item in descriptions)
        if across:
            warnings.append(
                f"{many(across, 'stated strand')} {agree(across, 'pairs', 'pair')} with a "
                "strand in another chain of their own "
                "structure and with none of their own. That is an ordinary sheet spanning two "
                "chains, not a fault; it is said because a chain read on its own would have "
                "been called unpaired."
            )
        permuted = [pair for pair in pairs if pair.circular_permutation_at is not None]
        if permuted:
            warnings.append(
                f"{len(permuted)} pairs match only once the second chain is cut and read from "
                "another residue, which is what a circular permutation looks like. The pairing "
                "of those pairs does not run in order along both chains, so their RMSD and "
                "identity describe a match the sequence alignment cannot reproduce. On "
                "generated folds the cut is named within about three residues of where the "
                "chain was really joined."
            )
        if config.pairing == "structure" and config.max_rmsd != _DEFAULT_RMSD:
            # It reached nothing: a shape pairing is judged on its TM-score. Better said than
            # left for the reader to work out from a threshold that moved no answer.
            warnings.append(
                f"max_rmsd was set to {config.max_rmsd:g} angstrom and decided nothing, because "
                "these chains were paired by shape and a shape pairing is judged on its "
                f"TM-score against min_tm_score ({config.min_tm_score:g}). Pair by sequence to "
                "have the deviation decide the fold."
            )
        short = [chain.name for chain in usable if len(chain) < _SHORT_CHAIN]
        # This used to be said only for structural pairing. The threshold it is about is the
        # TM-score, which both pairings are judged on, and a run that raises max_rmsd reaches it
        # from a sequence alignment too.
        if short:
            warnings.append(
                f"{len(short)} of {len(usable)} chains are shorter than {_SHORT_CHAIN} residues. "
                f"The same-fold threshold of {config.min_tm_score:g} was calibrated on whole "
                "domains; at this length a good superposition of part of one chain onto part of "
                "another reaches it without the two folds being related, so pairs near the "
                "threshold should be read as partial matches rather than shared folds."
            )
        skipped = compared - len(pairs)
        if skipped:
            warnings.append(
                f"{skipped} of {compared} pairs matched over too little of the shorter chain to "
                "be reported, so no deviation is given for them."
            )
        groups = cluster(pairs, names)
        same_fold = {
            (pair.first, pair.second) if pair.first <= pair.second else (pair.second, pair.first)
            for pair in pairs
            if pair.same_fold
        }
        linkage = [
            ClusterLinkage(
                members=len(members),
                pairs=len(member_pairs),
                pairs_linked=sum(pair in same_fold for pair in member_pairs),
            )
            for members, member_pairs in (
                (group.split(", "), pairs_within(group.split(", "))) for group in groups
            )
        ]
        chained = [entry for entry in linkage if entry.pairs_linked < entry.pairs]
        if chained:
            loosest = max(chained, key=lambda entry: entry.pairs - entry.pairs_linked)
            warnings.append(
                "Members not called the same fold as one another turned up in "
                f"{many(len(chained), 'cluster')}. The loosest has {loosest.members} chains, of "
                f"which {loosest.pairs_linked} of {loosest.pairs} pairs were called the same "
                "fold. Clusters are single linkage, so one chain resembling the next is enough to "
                "join them all."
            )
        of_cluster = {
            # "Fold", not "Cluster": the map's legend is titled Fold and the lone structures
            # are already "Own fold", so two words for one thing were on the same picture.
            name: f"Fold {number}" if ", " in group else "Own fold"
            for number, group in enumerate(groups, start=1)
            for name in group.split(", ")
        }
        placed = None
        if comparison.distances is not None and len(usable) <= MAXIMUM_POINTS:
            inputs.report_stage("map")
            placed = similarity_map(
                names,
                comparison.distances,
                distance="One minus the TM-score of the superposition",
                labels=of_cluster,
                label_name="Fold",
            )

        return EngineOutput(
            StructureResult(
                pairing=config.pairing,
                chain_count=len(usable),
                compared_pairs=compared,
                chains=descriptions,
                pairs=pairs,
                clusters=groups,
                cluster_linkage=linkage,
                chained_clusters=len(chained),
                similarity_map=placed,
                methods=[
                    (
                        "Residue pairing: structural alignment, TM-score maximised over gapless "
                        "threadings, the sequence alignment and, where the files state their "
                        "helices and strands, a pairing of those, each refined by re-pairing on "
                        "the distances it produces"
                        if config.pairing == "structure"
                        else "Residue pairing: global sequence alignment, BLOSUM62, gap costs 11 "
                        "and 1, with free end gaps"
                    ),
                    "Superposition: Kabsch rotation of the paired alpha carbons, reflections "
                    "excluded",
                    "Stated elements: each helix checked against the local geometry, and each "
                    "strand against the other strands of its chain, three residues or more "
                    "facing one another in order at 4.0 to 6.2 angstrom",
                    f"Reported: pairs covering at least {config.min_coverage:.0%} of the shorter "
                    f"chain over at least {config.min_aligned_residues} residues",
                    (
                        f"Same fold: TM-score at or above {config.min_tm_score:g} over the "
                        "shorter chain, single linkage"
                        if config.pairing == "structure"
                        else f"Same fold: RMSD at or below {config.max_rmsd:g} angstrom, "
                        "single linkage"
                    ),
                ],
                warnings=warnings,
                limitations=(
                    [*LIMITATIONS, *STRUCTURE_LIMITATIONS]
                    if config.pairing == "structure"
                    else [*LIMITATIONS, SEQUENCE_LIMITATION]
                ),
            )
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = StructureResult.model_validate(result)
        matched = sum(pair.same_fold for pair in parsed.pairs)
        by_shape = parsed.pairing == "structure"
        lines = [
            "# Protein structure report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Chains",
            "",
            f"{parsed.chain_count} chains. At most {_REPORTED_ROWS} rows are shown per table; "
            "the run's results contain all of them.",
            "",
            *table(
                [
                    "Chain",
                    "Residues",
                    "Radius of gyration",
                    "End to end",
                    "Helical (inferred)",
                    "Helical (stated)",
                    "Strand (stated)",
                ],
                [
                    [
                        escape(item.name),
                        str(item.length),
                        number(item.radius_of_gyration, 2),
                        number(item.end_to_end_distance, 2),
                        *(
                            "n/a" if fraction is None else f"{fraction:.0%}"
                            for fraction in (
                                item.helix_fraction,
                                item.stated_helix_fraction,
                                item.stated_strand_fraction,
                            )
                        ),
                    ]
                    for item in parsed.chains[:_REPORTED_ROWS]
                ],
            ),
            "## Superpositions",
            "",
            (
                "Residues were paired by shape, so the identity column says how often the "
                "residues that occupy the same position are the same residue, not how well the "
                "sequences align."
                if by_shape
                else "Residues were paired by sequence alignment."
            ),
            "",
            f"{matched} of {many(len(parsed.pairs), 'matched pair')} "
            f"{agree(len(parsed.pairs), 'is', 'are')} within the threshold, out of "
            f"{many(parsed.compared_pairs, 'pair')} compared, forming "
            f"{many(len(parsed.clusters), 'cluster')}.",
            "",
            *table(
                [
                    "Chain A",
                    "Chain B",
                    "Aligned",
                    "Coverage",
                    "Identity",
                    "RMSD",
                    *(["TM (short)", "TM (long)"] if by_shape else []),
                    "Cut at",
                    "Same fold",
                ],
                [
                    [
                        escape(pair.first),
                        escape(pair.second),
                        str(pair.aligned_residues),
                        f"{pair.coverage:.0%}",
                        f"{pair.sequence_identity:.0%}",
                        number(pair.rmsd, 2),
                        *(
                            [number(pair.tm_score, 3), number(pair.tm_score_longer, 3)]
                            if by_shape
                            else []
                        ),
                        (
                            str(pair.circular_permutation_at)
                            if pair.circular_permutation_at is not None
                            else ""
                        ),
                        "yes" if pair.same_fold else "no",
                    ]
                    for pair in parsed.pairs[:_REPORTED_ROWS]
                ],
            ),
            "Clusters:",
            "",
            *bullets(
                f"{escape(group)} ({entry.pairs_linked} of "
                f"{many(entry.pairs, 'pair')} called the same fold)"
                if entry.pairs
                else escape(group)
                for group, entry in zip(
                    parsed.clusters[:_REPORTED_ROWS],
                    parsed.cluster_linkage[:_REPORTED_ROWS],
                    strict=False,
                )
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
