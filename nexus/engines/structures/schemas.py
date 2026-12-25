from typing import Literal

from pydantic import BaseModel, Field

from nexus.engines.base import EngineConfig
from nexus.engines.clustering import ClusterLinkage
from nexus.engines.ordination import SimilarityMap


class StructureConfig(EngineConfig):
    pairing: Literal["structure", "sequence"] = Field(
        default="structure",
        description=(
            "How residues are paired: by shape, which finds a shared fold between unrelated "
            "sequences, or by sequence alignment, which only pairs residues that align"
        ),
    )
    min_tm_score: float = Field(
        default=0.5,
        gt=0,
        lt=1,
        description=(
            "TM-score at or above which two chains are treated as the same fold, when they "
            "are paired by shape. 0.5 is the published fold-level threshold."
        ),
    )
    max_rmsd: float = Field(
        default=4.0,
        gt=0,
        le=20,
        description=(
            "Angstrom. Pairs above this are reported but not treated as the same fold. Read "
            "only when residues are paired by sequence: a shape pairing has a TM-score, and "
            "min_tm_score decides the fold there."
        ),
    )
    min_aligned_residues: int = Field(
        default=20,
        ge=5,
        le=1000,
        description="A superposition over fewer paired residues is not reported",
    )
    min_coverage: float = Field(
        default=0.6, gt=0, le=1, description="Share of the shorter chain that must be paired"
    )
    max_pairs: int = Field(
        default=5000, ge=1, le=200_000, description="Refuse a dataset needing more superpositions"
    )
    find_circular_permutations: bool = Field(
        default=False,
        description=(
            "Also try cutting the second chain and reading it from there, which is how a fold "
            "whose pieces come in another order can be matched. Tried where the ordinary "
            "alignment does not call the pair the same fold, and where it does but left a "
            "tenth of the shorter chain unmatched, since a permutation still matches most of "
            "the way. Costs seconds a pair"
        ),
    )
    permutation_length_limit: int = Field(
        default=400,
        ge=50,
        le=2000,
        description="Longest chain the permutation search is run on, since it costs a search a cut",
    )


class StatedElement(BaseModel):
    """An element the file states but its coordinates don't bear out."""

    element: str
    first_residue: int
    last_residue: int
    residues: int
    confirmed_fraction: float = Field(
        description="Share of the element's residues whose local geometry matches it"
    )


class ChainDescription(BaseModel):
    name: str
    structure: str
    chain: str
    length: int
    radius_of_gyration: float
    end_to_end_distance: float
    helix_fraction: float | None = Field(
        description="Share of residues whose local geometry matches an alpha helix"
    )
    stated_helix_fraction: float | None = Field(
        default=None,
        description=(
            "Share of residues the file states to be in a helix. None when it states nothing, "
            "which is usual for a predicted model."
        ),
    )
    stated_strand_fraction: float | None = Field(
        default=None, description="Share of residues the file states to be in a strand"
    )
    unconfirmed_helices: list[StatedElement] = Field(
        default_factory=list,
        description="Helices the file states that its own coordinates do not show",
    )
    unpaired_strands: list[StatedElement] = Field(
        default_factory=list,
        description=(
            "Strands the file states that pair with no other strand anywhere in their own "
            "structure, their own chain and its siblings both. A sheet can still be completed "
            "by a chain this dataset does not hold, so this names something to look at"
        ),
    )
    strands_paired_across_chains: int = Field(
        default=0,
        description=(
            "Stated strands of this chain whose partner is in another chain of the same "
            "structure, which is where a sheet's other half commonly is"
        ),
    )


class StructurePair(BaseModel):
    first: str
    second: str
    aligned_residues: int
    coverage: float
    sequence_identity: float
    rmsd: float = Field(description="Angstrom, over the paired alpha carbons")
    tm_score: float | None = Field(
        default=None,
        description=(
            "TM-score of the superposition, normalised by the shorter chain. None when the "
            "residues were paired by sequence alignment rather than by shape."
        ),
    )
    circular_permutation_at: int | None = Field(
        default=None,
        description=(
            "The residue of the second chain the match starts from, when the two share a fold "
            "only once that chain is cut and rejoined there"
        ),
    )
    tm_score_longer: float | None = Field(
        default=None, description="The same score normalised by the longer chain"
    )
    same_fold: bool = Field(
        description="The TM-score reached min_tm_score, or where no TM-score could be taken, the "
        "RMSD stayed under max_rmsd. A convention about a number, not a judgment about the two "
        "proteins"
    )


class StructureResult(BaseModel):
    pairing: Literal["structure", "sequence"] = "sequence"
    chain_count: int
    compared_pairs: int
    chains: list[ChainDescription]
    pairs: list[StructurePair]
    clusters: list[str]
    cluster_linkage: list[ClusterLinkage] = Field(
        default_factory=list,
        description="One entry per cluster, in the same order, saying how much of it met the rule",
    )
    chained_clusters: int = Field(
        default=0,
        description=(
            "Clusters holding members that were not called the same fold as one another, so "
            "single linkage reached them through somebody else"
        ),
    )
    similarity_map: SimilarityMap | None = Field(
        default=None,
        description=(
            "The chains placed by how far their superpositions fall short of a perfect one, "
            "drawn only where every pair was compared and paired by shape"
        ),
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
