"""Map probes onto genes, so different platforms can be compared.

The mapping has to come from the platform's annotation. Probes with no gene, or more than one, are
dropped and counted.
"""

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.manifest import DatasetManifest, FileRole

FEATURE_COLUMN = "feature_id"
GENE_COLUMN = "gene_symbol"
# The stable identifier beside the symbol. A symbol is renamed between annotation builds; an
# Entrez gene id is not, which is what makes two cohorts annotated years apart comparable.
ENTREZ_COLUMN = "gene_id"
# The separator GEO's platform annotations use for a probe that matches several genes.
MULTIPLE = "///"


class GeneAggregation(BaseModel):
    genes: int
    features_used: int
    features_without_gene: int
    features_with_several_genes: int
    features_per_gene_median: float
    features_per_gene_maximum: int
    method: str


@dataclass(frozen=True)
class GeneMatrix:
    values: pd.DataFrame
    aggregation: GeneAggregation


def read_annotation(path: Path, column: str = GENE_COLUMN) -> dict[str, str]:
    """An empty gene means the probe measures none."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or FEATURE_COLUMN not in reader.fieldnames:
            raise InvalidInputError(f"{path.name}: no column {FEATURE_COLUMN!r}")
        if column not in reader.fieldnames:
            raise InvalidInputError(
                f"{path.name}: no column {column!r}. An annotation fetched before this column "
                "existed has to be fetched again to be used this way"
            )
        annotation: dict[str, str] = {}
        for row in reader:
            feature = (row[FEATURE_COLUMN] or "").strip()
            if not feature:
                continue
            if feature in annotation:
                raise InvalidInputError(f"{path.name}: {feature!r} appears twice")
            annotation[feature] = (row[column] or "").strip()
    if not annotation:
        raise InvalidInputError(f"{path.name}: no features")
    return annotation


def load_annotation(
    manifest: DatasetManifest, paths: Mapping[str, Path], column: str = GENE_COLUMN
) -> dict[str, str]:
    file = manifest.optional_file(FileRole.FEATURE_ANNOTATION)
    if file is None:
        raise InvalidInputError(
            "This dataset carries no feature annotation, so its features cannot be mapped onto "
            "genes. Fetch it again asking for gene symbols, or analyse it by feature instead"
        )
    return read_annotation(paths[file.name], column)


def to_genes(
    values: pd.DataFrame, annotation: Mapping[str, str], identifier: str = GENE_COLUMN
) -> GeneMatrix:
    """Median of each gene's probes. A mean is thrown off by one bad probe."""
    genes = {
        name: annotation.get(str(name), "")
        for name in values.columns
        if annotation.get(str(name), "")
    }
    several = {name for name, gene in genes.items() if MULTIPLE in gene}
    usable = {name: gene for name, gene in genes.items() if name not in several}
    if not usable:
        raise InvalidInputError(
            "No feature of this matrix maps to exactly one gene, so it cannot be collapsed onto "
            "genes. The annotation may be for another platform"
        )
    by_gene = values[list(usable)].T.groupby(pd.Index(usable.values(), name=identifier)).median().T
    counts = pd.Series(list(usable.values())).value_counts()
    return GeneMatrix(
        values=by_gene.sort_index(axis=1),
        aggregation=GeneAggregation(
            genes=by_gene.shape[1],
            features_used=len(usable),
            features_without_gene=values.shape[1] - len(genes),
            features_with_several_genes=len(several),
            features_per_gene_median=float(counts.median()),
            features_per_gene_maximum=int(counts.max()),
            method=f"median of the features of each {identifier}, on the log2 scale",
        ),
    )
