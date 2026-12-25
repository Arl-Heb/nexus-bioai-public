from typing import Literal

from pydantic import BaseModel, Field

from nexus.chem import ALERT_CATALOGUES, AlertCatalogue
from nexus.engines.base import EngineConfig
from nexus.engines.ordination import SimilarityMap


class CompoundConfig(EngineConfig):
    alert_catalogues: list[AlertCatalogue] = Field(
        default_factory=lambda: list(ALERT_CATALOGUES),
        min_length=1,
        description=(
            "Which published alert catalogues to apply. They warn about different things and "
            "each alert is reported with the catalogue that raised it."
        ),
    )
    similarity_threshold: float = Field(
        default=0.7,
        gt=0,
        le=1,
        description="Tanimoto similarity above which two compounds count as neighbours",
    )
    max_pairs: int = Field(
        default=2_000_000, ge=1, description="Refuse a dataset needing more pair comparisons"
    )
    clustering: Literal["butina", "single_linkage", "average_linkage"] = Field(
        default="butina",
        description=(
            "butina groups compounds around the most connected ones; single_linkage joins any two "
            "compounds linked through a chain of neighbours, however far apart they are; "
            "average_linkage builds a tree over every pair and cuts it at the similarity "
            "threshold, so the report can say how far apart two clusters are"
        ),
    )
    max_hierarchy_compounds: int = Field(
        default=2000,
        ge=2,
        le=20_000,
        description="Above this many compounds no tree is built, because it needs every pair",
    )
    report_neighbours: int = Field(
        default=500, ge=1, le=100_000, description="Closest pairs listed in the result"
    )
    standardise: bool = Field(
        default=True,
        description=(
            "Profile the largest fragment, neutralised and in its canonical tautomer, instead of "
            "the structure exactly as supplied"
        ),
    )


class ClusterMerge(BaseModel):
    left: str
    right: str
    distance: float = Field(description="One minus the average Tanimoto between the two groups")
    size: int = Field(description="Compounds under the join")


class StructuralAlert(BaseModel):
    """Keep the catalogue with the alert; the three mean different things."""

    catalogue: str
    name: str


class CatalogueCount(BaseModel):
    catalogue: str
    compounds: int = Field(description="Compounds with at least one alert from this catalogue")
    alerts: int = Field(description="Distinct filters of this catalogue that matched something")


class CompoundDescriptors(BaseModel):
    compound_id: str
    canonical_smiles: str
    molecular_weight: float
    log_p: float = Field(description="Wildman-Crippen estimate, not a measurement")
    polar_surface_area: float
    hydrogen_bond_donors: int
    hydrogen_bond_acceptors: int
    rotatable_bonds: int
    rings: int
    aromatic_rings: int
    fraction_sp3: float
    drug_likeness: float = Field(description="Bickerton's QED, between 0 and 1")
    lipinski_violations: int
    passes_veber: bool = Field(
        description="At most 10 rotatable bonds and a polar surface of at most 140 square "
        "angstroms, as Veber's rules have it. An oral drug rule of thumb, not a measurement"
    )
    alerts: list[StructuralAlert] = Field(
        default_factory=list,
        description="Structural alerts, each with the catalogue that raised it",
    )


class StandardisationSummary(BaseModel):
    applied: bool = Field(
        description="Whether the run asked for the structures to be cleaned up before describing "
        "them. The numbers below are zero either way when nothing needed changing"
    )
    changed: int = Field(default=0, description="Compounds whose structure cleanup altered")
    desalted: int = Field(default=0, description="Compounds a counter-ion was taken off")
    neutralised: int = Field(default=0, description="Compounds a charge was balanced on")
    retautomerised: int = Field(
        default=0, description="Compounds redrawn as another tautomer of the same molecule"
    )
    tautomers_skipped: int = Field(
        default=0, description="Too large for tautomer enumeration, so left as drawn"
    )
    merged_groups: list[str] = Field(
        default_factory=list,
        description="Identifiers that are the same compound once standardised",
    )


class ScaffoldGroup(BaseModel):
    scaffold: str = Field(description="Bemis-Murcko scaffold as canonical SMILES")
    compound_count: int
    members: list[str]


class SimilarPair(BaseModel):
    first: str
    second: str
    tanimoto: float
    same_scaffold: bool = Field(
        description="The two compounds have the same Bemis-Murcko scaffold, exactly. A pair can "
        "be very similar and fail this, where the substitution reached the ring system"
    )


class PropertySummary(BaseModel):
    name: str
    mean: float
    minimum: float
    maximum: float


class CompoundResult(BaseModel):
    compound_count: int
    standardisation: StandardisationSummary = StandardisationSummary(applied=False)
    compared_pairs: int
    descriptors: list[CompoundDescriptors]
    properties: list[PropertySummary]
    lipinski_passing: int
    alerted_compounds: int
    alerts_by_catalogue: list[CatalogueCount] = Field(default_factory=list)
    scaffolds: list[ScaffoldGroup]
    neighbours: list[SimilarPair] = Field(
        default_factory=list,
        description=(
            "The closest pairs above the threshold, most similar first, up to the run's "
            "report_neighbours. `neighbour_count` says how many pairs passed the threshold."
        ),
    )
    neighbour_count: int = Field(
        default=0, description="Pairs above the similarity threshold, before the reporting cap"
    )
    clusters: list[str]
    clustering: str = Field(default="butina", description="How the clusters were formed")
    cluster_heights: list[float] = Field(
        default_factory=list,
        description=(
            "For a tree, the distance at which each reported cluster was joined together; "
            "0 for a cluster of one compound"
        ),
    )
    similarity_map: SimilarityMap | None = Field(
        default=None,
        description=(
            "The compounds placed by how dissimilar their fingerprints are, so the shape of the "
            "set can be seen rather than read off a list of pairs"
        ),
    )
    merges: list[ClusterMerge] = Field(
        default_factory=list, description="The joins of the tree, closest first"
    )
    tree: str = Field(
        default="", description="The tree in Newick notation, empty when none was built"
    )
    cut_height: float = Field(
        default=0.0,
        description=(
            "The distance the tree was cut at to give the clusters, which is one minus the "
            "similarity threshold. 0 when no tree was built"
        ),
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
