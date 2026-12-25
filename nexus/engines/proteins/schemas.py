from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from nexus.engines.base import EngineConfig
from nexus.engines.clustering import ClusterLinkage
from nexus.engines.ordination import SimilarityMap


class ProteinConfig(EngineConfig):
    similarity: bool = Field(default=True, description="Compare every pair of sequences")
    max_e_value: float = Field(
        default=1e-3, gt=0, le=10, description="Weaker matches than this are not reported"
    )
    cluster_identity: float = Field(
        default=0.3, ge=0, le=1, description="Lowest identity that links two sequences"
    )
    cluster_coverage: float = Field(
        default=0.7, ge=0, le=1, description="Lowest coverage, of both sequences, for a link"
    )
    max_alignment_cells: int = Field(
        default=5_000_000_000,
        ge=1,
        le=1_000_000_000_000,
        description="Refuse larger comparisons; 5e9 cells take a few minutes on one core",
    )


SearchTool = Literal["blastp", "phmmer", "hmmscan"]


class DatabaseSearchConfig(EngineConfig):
    reference_dataset_version_id: UUID = Field(
        description="A registered protein dataset version to search against"
    )
    tool: SearchTool = Field(
        default="blastp",
        description="blastp reports identity; phmmer is more sensitive to distant relatives",
    )
    max_e_value: float = Field(
        default=1e-3, gt=0, le=10, description="Weaker matches than this are not reported"
    )
    max_hits_per_query: int = Field(
        default=50, ge=1, le=5000, description="Hits kept for each sequence searched"
    )


class DatabaseHit(BaseModel):
    query: str
    target: str
    target_description: str
    identity: float | None = Field(
        description="None for phmmer and hmmscan, which report no identity"
    )
    query_coverage: float
    target_coverage: float
    e_value: float
    bit_score: float


class ReferenceDescription(BaseModel):
    dataset_id: str
    version: int
    content_sha256: str
    sequence_count: int


class DatabaseSearchResult(BaseModel):
    tool: SearchTool
    tool_version: str
    arguments: list[str]
    reference: ReferenceDescription
    query_count: int
    matched_queries: int
    hits: list[DatabaseHit]
    methods: list[str]
    warnings: list[str]
    limitations: list[str]


class SequenceDescriptors(BaseModel):
    """The physicochemical values are None for sequences with non-standard residues."""

    identifier: str
    description: str
    length: int
    composition: dict[str, float] = Field(description="Share of each residue that occurs")
    molecular_weight: float | None = Field(description="Average mass in daltons, unmodified")
    isoelectric_point: float | None
    gravy: float | None = Field(description="Mean Kyte-Doolittle hydropathy")
    aromaticity: float | None
    instability_index: float | None = Field(description="Guruprasad index")


class SimilarityHit(BaseModel):
    sequence_a: str
    sequence_b: str
    identity: float = Field(description="Identical residues divided by alignment columns")
    coverage_a: float
    coverage_b: float
    alignment_columns: int
    raw_score: float
    bit_score: float
    e_value: float = Field(
        description=(
            "Expected chance matches over all compared pairs, by Karlin-Altschul with BLAST's "
            "parameters for this matrix. Measured against sequences of the same composition and "
            "no shared ancestry it errs low by about half, so it is a bound rather than a rate"
        )
    )


class SequenceClusterLinkage(ClusterLinkage):
    pairs_unmatched: int = Field(
        description=(
            "Pairs whose own comparison was not significant. Above zero the group is held "
            "together by a path through other members, not by mutual similarity"
        )
    )
    weakest_identity: float = Field(
        description="Lowest identity between any two members; zero where there was no match"
    )


class ProteinResult(BaseModel):
    sequence_count: int
    descriptors: list[SequenceDescriptors]
    compared_pairs: int
    hits: list[SimilarityHit]
    clusters: list[list[str]] = Field(description="Groups of two or more linked sequences")
    cluster_linkage: list[SequenceClusterLinkage] = Field(
        default_factory=list,
        description="One entry per cluster, in the same order, saying how much of it met the rule",
    )
    chained_clusters: int = Field(
        default=0,
        description=(
            "Clusters holding at least one pair of members with no significant match between "
            "them, so single linkage reached them through somebody else"
        ),
    )
    similarity_map: SimilarityMap | None = Field(
        default=None,
        description=(
            "The sequences placed by how far their alignments fall short of a perfect one, so "
            "the shape of the set can be seen rather than read off a list of pairs"
        ),
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
