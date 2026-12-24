"""The protein engines."""

from collections import Counter
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from nexus.core.errors import InvalidInputError
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.datasets.profiles import library_path, load_profiles
from nexus.datasets.sequences import load_sequences
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.ordination import MAXIMUM_POINTS, similarity_map
from nexus.engines.proteins.analysis import alignment_cells, cluster, compare_all, describe
from nexus.engines.proteins.schemas import (
    DatabaseSearchConfig,
    DatabaseSearchResult,
    ProteinConfig,
    ProteinResult,
    ReferenceDescription,
    SimilarityHit,
)
from nexus.engines.proteins.search import search, search_profiles
from nexus.engines.reporting import (
    BANNER,
    bullets,
    dataset_section,
    escape,
    number,
    reproducibility_section,
    table,
)

_REPORTED_ROWS = 50
LIMITATIONS = [
    "Everything here is computed from sequence alone. Nothing is experimentally confirmed.",
    "Significant similarity suggests common ancestry. It does not prove the same function.",
    "Distant relatives can be missed; profile methods such as HMMER are more sensitive.",
    "E-values assume typical residue composition and are not corrected for biased or repetitive "
    "sequences, which can produce false matches.",
    "Descriptors ignore folding, cleavage and modifications. The instability index is a "
    "statistical estimate, not a measured stability.",
    "Clusters use single linkage, so proteins that share only one domain can be chained together.",
]


class ProteinSequenceEngine:
    kind: ClassVar[str] = "protein_sequence_analysis"
    modality: ClassVar[Modality] = Modality.PROTEIN
    config_type: ClassVar[type[EngineConfig]] = ProteinConfig

    def run(self, config: ProteinConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        sequences = load_sequences(inputs.manifest, inputs.files, reading)
        cells = alignment_cells(sequences)
        if config.similarity and cells > config.max_alignment_cells:
            raise InvalidInputError(
                f"Comparing all pairs needs {cells:.1e} alignment cells, above the limit of "
                f"{config.max_alignment_cells:.1e}. Use fewer sequences, raise "
                "max_alignment_cells, or turn similarity off."
            )
        inputs.report_stage("descriptors")
        descriptors = [describe(sequence) for sequence in sequences]
        methods = ["Descriptors: Biopython ProtParam"]
        hits: list[SimilarityHit] = []
        pairs = 0
        distances: NDArray[np.float64] | None = None
        if config.similarity:
            inputs.report_stage("similarity")
            hits, distances = compare_all(sequences, config.max_e_value)
            pairs = len(sequences) * (len(sequences) - 1) // 2
            methods += [
                "Similarity: Smith-Waterman local alignment of every pair, BLOSUM62, gap costs "
                "11 (open) and 1 (extend)",
                "Significance: Karlin-Altschul statistics with BLAST's parameters for this "
                "scoring, corrected for the number of pairs",
                f"Clusters: single linkage at {config.cluster_identity:.0%} identity and "
                f"{config.cluster_coverage:.0%} coverage of both sequences",
            ]
        incomplete = sum(not sequence.is_standard for sequence in sequences)
        warnings = list(reading)
        if incomplete:
            warnings.append(
                f"{incomplete} sequences contain non-standard residues, so their physicochemical "
                "descriptors were not computed."
            )
        groups = cluster(hits, config)
        placed = None
        if distances is not None and len(sequences) <= MAXIMUM_POINTS:
            inputs.report_stage("map")
            clustered = {
                name: f"Cluster {number}"
                for number, group in enumerate(groups, start=1)
                for name in group
            }
            placed = similarity_map(
                [item.identifier for item in sequences],
                distances,
                distance="One minus the alignment score over the two sequences' own scores",
                labels={
                    item.identifier: clustered.get(item.identifier, "No cluster")
                    for item in sequences
                },
                label_name="Cluster",
            )

        return EngineOutput(
            ProteinResult(
                sequence_count=len(sequences),
                descriptors=descriptors,
                compared_pairs=pairs,
                hits=hits,
                clusters=groups,
                similarity_map=placed,
                methods=methods,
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
        parsed = ProteinResult.model_validate(result)
        lines = [
            "# Protein sequence report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Descriptors",
            "",
            f"{parsed.sequence_count} sequences. At most {_REPORTED_ROWS} rows are shown per "
            "table; the run's results contain all of them.",
            "",
            *table(
                ["Sequence", "Length", "Mass (Da)", "pI", "GRAVY", "Aromaticity", "Instability"],
                [
                    [
                        escape(item.identifier),
                        str(item.length),
                        number(item.molecular_weight, 1),
                        number(item.isoelectric_point, 2),
                        number(item.gravy),
                        number(item.aromaticity),
                        number(item.instability_index, 1),
                    ]
                    for item in parsed.descriptors[:_REPORTED_ROWS]
                ],
            ),
            "## Similar sequences",
            "",
            f"{len(parsed.hits)} significant matches among {parsed.compared_pairs} compared "
            f"pairs, forming {len(parsed.clusters)} clusters.",
            "",
            *table(
                ["Sequence A", "Sequence B", "Identity", "Coverage A", "Coverage B", "Bits",
                 "E-value"],
                [
                    [
                        escape(hit.sequence_a),
                        escape(hit.sequence_b),
                        f"{hit.identity:.0%}",
                        f"{hit.coverage_a:.0%}",
                        f"{hit.coverage_b:.0%}",
                        number(hit.bit_score, 1),
                        f"{hit.e_value:.1e}",
                    ]
                    for hit in parsed.hits[:_REPORTED_ROWS]
                ],
            ),
            "Clusters:",
            "",
            *bullets(escape(group) for group in parsed.clusters[:_REPORTED_ROWS]),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]  # fmt: skip
        return "\n".join(lines)


SEARCH_LIMITATIONS = [
    "Hits are sequence matches against the reference dataset only. A protein absent from that "
    "dataset cannot be found, so absence of hits is not evidence of novelty.",
    "Significant similarity suggests common ancestry. It does not prove the same function.",
    "E-values depend on the size of the reference dataset, so they are not comparable between "
    "searches against different references.",
    "BLAST is a heuristic: it can miss distant relatives that a full alignment would find. "
    "phmmer is more sensitive but reports no sequence identity.",
    "A profile search answers which family a query resembles, not which sequence. A profile is "
    "only as good as the alignment it was built from, and a family the library does not model "
    "cannot be found however well it is conserved.",
    "Neither tool corrects for biased or repetitive sequences, which can produce false matches.",
]


class ProteinDatabaseSearchEngine:
    kind: ClassVar[str] = "protein_database_search"
    modality: ClassVar[Modality] = Modality.PROTEIN
    # blastp and phmmer search sequences; hmmscan searches a library of family profiles.
    reference_modalities: ClassVar[set[Modality]] = {Modality.PROTEIN, Modality.PROFILE}
    config_type: ClassVar[type[EngineConfig]] = DatabaseSearchConfig

    def run(self, config: DatabaseSearchConfig, inputs: EngineInputs) -> EngineOutput:
        if inputs.reference is None:
            raise InvalidInputError("The reference dataset version was not resolved")
        inputs.report_stage("loading")
        reading: list[str] = []
        queries = load_sequences(inputs.manifest, inputs.files, reading)
        reference = inputs.reference.manifest
        profiles = reference.biology.modality is Modality.PROFILE
        if profiles != (config.tool == "hmmscan"):
            raise InvalidInputError(
                "hmmscan searches a profile library and the other tools search sequences, so "
                f"the tool and the reference have to match: {config.tool!r} was asked for "
                f"against a {reference.biology.modality} reference"
            )
        inputs.report_stage("searching")
        if profiles:
            library = load_profiles(reference, inputs.reference.files, reading)
            targets_described = len(library)
            hits, tool = search_profiles(
                queries,
                library_path(reference, inputs.reference.files),
                config.max_e_value,
                config.max_hits_per_query,
                inputs.n_jobs,
            )
        else:
            targets = load_sequences(reference, inputs.reference.files, reading)
            targets_described = len(targets)
            hits, tool = search(
                queries,
                targets,
                config.tool,
                config.max_e_value,
                config.max_hits_per_query,
                inputs.n_jobs,
            )
        warnings = list(reading)
        matched = len({hit.query for hit in hits})
        if matched < len(queries):
            warnings.append(
                f"{len(queries) - matched} of {len(queries)} query sequences had no hit at or "
                f"below E-value {config.max_e_value:g}."
            )
        per_query = Counter(hit.query for hit in hits)
        truncated = sum(1 for count in per_query.values() if count == config.max_hits_per_query)
        if truncated:
            warnings.append(
                f"{truncated} queries reached the limit of {config.max_hits_per_query} hits, so "
                "weaker matches for them were dropped."
            )
        return EngineOutput(
            DatabaseSearchResult(
                tool=tool.tool,
                tool_version=tool.version,
                arguments=tool.arguments,
                reference=ReferenceDescription(
                    dataset_id=inputs.reference.dataset_id,
                    version=inputs.reference.version,
                    content_sha256=inputs.reference.content_sha256,
                    sequence_count=targets_described,
                ),
                query_count=len(queries),
                matched_queries=matched,
                hits=hits,
                methods=[
                    f"Search: {tool.tool} {tool.version}",
                    f"Arguments: {' '.join(tool.arguments)}",
                    f"Reported: at most {config.max_hits_per_query} hits per query at E-value "
                    f"{config.max_e_value:g} or better",
                ],
                warnings=warnings,
                limitations=SEARCH_LIMITATIONS,
            )
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = DatabaseSearchResult.model_validate(result)
        lines = [
            "# Protein database search report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Reference dataset",
            "",
            *bullets(
                [
                    f"Dataset: {escape(parsed.reference.dataset_id)} "
                    f"version {parsed.reference.version}",
                    f"Content checksum: `{parsed.reference.content_sha256}`",
                    f"Sequences: {parsed.reference.sequence_count}",
                ]
            ),
            "## Methods",
            "",
            *bullets(escape(method) for method in parsed.methods),
            "## Hits",
            "",
            f"{parsed.matched_queries} of {parsed.query_count} queries matched, with "
            f"{len(parsed.hits)} hits in total. At most {_REPORTED_ROWS} rows are shown; the "
            "run's results contain all of them.",
            "",
            *table(
                ["Query", "Target", "Identity", "Query cov.", "Target cov.", "Bits", "E-value"],
                [
                    [
                        escape(hit.query),
                        escape(hit.target),
                        "n/a" if hit.identity is None else f"{hit.identity:.0%}",
                        f"{hit.query_coverage:.0%}",
                        f"{hit.target_coverage:.0%}",
                        number(hit.bit_score, 1),
                        f"{hit.e_value:.1e}",
                    ]
                    for hit in parsed.hits[:_REPORTED_ROWS]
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
