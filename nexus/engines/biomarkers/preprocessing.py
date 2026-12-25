"""Per-sample transforms only.

Anything that learns across samples (imputing, scaling, selection) goes in the model pipeline, or it
leaks.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from nexus.core.errors import InvalidInputError
from nexus.datasets.expression import ExpressionData
from nexus.datasets.features import (
    ENTREZ_COLUMN,
    GENE_COLUMN,
    GeneAggregation,
    load_annotation,
    to_genes,
)
from nexus.datasets.manifest import DatasetManifest, MetadataColumns, ValueScale
from nexus.engines.biomarkers.schemas import FeatureSpace

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    from nexus.engines.biomarkers.schemas import BiomarkerConfig


@dataclass(frozen=True)
class AnalysisData:
    """Everything shares the same sample index."""

    raw: pd.DataFrame
    log2: pd.DataFrame
    labels: pd.Series
    subjects: pd.Series
    batches: pd.Series | None
    # A hash of each sample's complete profile; equal hashes reveal copied samples.
    profiles: pd.Series
    metadata: pd.DataFrame
    transformation: str
    excluded_samples: int


def _log2_plus_one(values: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.log2(values.to_numpy() + 1), values.index, values.columns)


def to_log2(values: pd.DataFrame, scale: ValueScale) -> tuple[pd.DataFrame, str]:
    if scale is ValueScale.LOG2:
        return values, "None; values were supplied on a log2 scale"
    if scale is ValueScale.LINEAR:
        return _log2_plus_one(values), "log2(x + 1)"
    library_size = values.sum(axis=1)
    if (library_size <= 0).any():
        raise InvalidInputError("Some samples have no counts, so they cannot be normalised")
    per_million = values.div(library_size, axis=0) * 1e6
    return _log2_plus_one(per_million), "log2(counts per million + 1)"


def prepare(
    data: ExpressionData,
    columns: MetadataColumns,
    scale: ValueScale,
    label_column: str,
    positive_class: str,
    negative_class: str,
) -> AnalysisData:
    if label_column not in data.metadata.columns:
        raise InvalidInputError(f"The label column {label_column!r} is not in the metadata")
    if label_column in (columns.subject_id, columns.batch):
        raise InvalidInputError("The label column cannot also be the subject or batch column")
    if positive_class == negative_class:
        raise InvalidInputError(
            f"The positive and negative class are both {positive_class!r}, so the contrast has "
            "only one side"
        )
    label_text = data.metadata[label_column]
    for name in (positive_class, negative_class):
        if not (label_text == name).any():
            raise InvalidInputError(f"No sample has the label {name!r}")
    keep = label_text.isin([positive_class, negative_class])
    metadata, raw = data.metadata[keep], data.values[keep]
    log2, transformation = to_log2(raw, scale)
    subjects = metadata[columns.subject_id] if columns.subject_id else metadata.index.to_series()
    return AnalysisData(
        raw=raw,
        log2=log2,
        labels=(metadata[label_column] == positive_class).astype(int),
        subjects=subjects.rename("subject"),
        batches=metadata[columns.batch] if columns.batch else None,
        profiles=pd.util.hash_pandas_object(raw, index=False),
        metadata=metadata,
        transformation=transformation,
        excluded_samples=int((~keep).sum()),
    )


def require_columns(data: AnalysisData, columns: Sequence[str]) -> None:
    for name in columns:
        if name not in data.metadata.columns:
            raise InvalidInputError(f"The column {name!r} is not in the metadata")
        if data.metadata[name].isna().any():
            raise InvalidInputError(f"The column {name!r} has empty cells")


COVARIATE_PREFIX = "covariate:"


def covariate_frame(
    metadata: pd.DataFrame, categorical: Sequence[str], numeric: Sequence[str]
) -> pd.DataFrame:
    """Renamed so a covariate can't clash with a gene."""
    columns = {
        f"{COVARIATE_PREFIX}{name}": metadata[name].astype("string") for name in categorical
    } | {
        f"{COVARIATE_PREFIX}{name}": pd.to_numeric(metadata[name], errors="coerce")
        for name in numeric
    }
    return pd.DataFrame(columns, index=metadata.index)


def covariate_columns(config: "BiomarkerConfig") -> tuple[Sequence[str], Sequence[str]]:
    if not config.model_covariates:
        return (), ()
    return list(config.categorical_covariates), list(config.numeric_covariates)


def model_inputs(
    data: AnalysisData, categorical: Sequence[str], numeric: Sequence[str]
) -> pd.DataFrame:
    if not categorical and not numeric:
        return data.log2
    return pd.concat([data.log2, covariate_frame(data.metadata, categorical, numeric)], axis=1)


def subset(data: AnalysisData, rows: npt.NDArray[np.intp]) -> AnalysisData:
    return AnalysisData(
        raw=data.raw.iloc[rows],
        log2=data.log2.iloc[rows],
        labels=data.labels.iloc[rows],
        subjects=data.subjects.iloc[rows],
        batches=None if data.batches is None else data.batches.iloc[rows],
        profiles=data.profiles.iloc[rows],
        metadata=data.metadata.iloc[rows],
        transformation=data.transformation,
        excluded_samples=0,
    )


def subject_digests(subjects: pd.Series) -> list[str]:
    """SHA-256 per subject, to spot shared people between cohorts without storing their ids."""
    return sorted(
        {hashlib.sha256(str(subject).strip().encode("utf-8")).hexdigest() for subject in subjects}
    )


def in_feature_space(
    data: AnalysisData,
    space: FeatureSpace,
    manifest: DatasetManifest,
    paths: Mapping[str, Path],
) -> tuple[AnalysisData, GeneAggregation | None]:
    """Collapse onto genes if asked, after log2 and before anything is fitted. Raw values stay as
    they were.
    """
    if space is FeatureSpace.FEATURE:
        return data, None
    column = ENTREZ_COLUMN if space is FeatureSpace.ENTREZ_GENE else GENE_COLUMN
    genes = to_genes(data.log2, load_annotation(manifest, paths, column), column)
    return replace(data, log2=genes.values), genes.aggregation


def match_distribution(values: pd.DataFrame, reference: Sequence[float]) -> pd.DataFrame:
    """Quantile-normalise each sample onto a stored reference curve.

    For models moving between technologies, where only the order of genes carries over. Ties share
    an average rank; missing stays missing.
    """
    curve = np.asarray(reference, dtype=float)
    positions = np.linspace(0.0, 1.0, len(curve))
    original = values.to_numpy(dtype=float)
    matched = original.copy()
    for index in range(len(original)):
        present = ~np.isnan(original[index])
        if present.sum() < 2:
            continue
        ranks = stats.rankdata(original[index][present], method="average")
        percentiles = (ranks - 1.0) / (present.sum() - 1.0)
        matched[index][present] = np.interp(percentiles, positions, curve)
    return pd.DataFrame(matched, index=values.index, columns=values.columns)
