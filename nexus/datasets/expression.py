"""Read expression matrices and their sample metadata. Shared by registration and the engine, so
both use the same rules.
"""

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import (
    MATRIX_ROLE,
    DatasetManifest,
    FileRole,
    Measurement,
    MetadataColumns,
    Orientation,
    ValueScale,
)

_SEPARATORS = {".csv": ",", ".tsv": "\t"}
# log2 of the largest plausible count is far below this value.
_MAX_PLAUSIBLE_LOG2 = 40


class ExpressionSummary(BaseModel):
    sample_count: int
    feature_count: int
    missing_fraction: float
    metadata_columns: list[str]


@dataclass(frozen=True)
class ExpressionData:
    """Samples in rows, metadata in the same order."""

    values: pd.DataFrame
    metadata: pd.DataFrame


ExpressionCheck = DatasetCheck[ExpressionData, ExpressionSummary]


def _read_table(
    path: Path, file_name: str, check: ExpressionCheck, *, as_text: bool
) -> pd.DataFrame | None:
    """Records an error if it fails."""
    separator = _SEPARATORS.get(Path(file_name).suffix.lower())
    if separator is None:
        check.error("unsupported_format", f"{file_name}: only .csv and .tsv files are supported")
        return None
    try:
        # pandas renames repeated headers, so look for them first.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, delimiter=separator), [])
        table = pd.read_csv(
            path,
            sep=separator,
            encoding="utf-8-sig",
            dtype=str if as_text else None,
            low_memory=False,
        )
    except UnicodeDecodeError:
        check.error("not_utf8", f"{file_name}: the file is not UTF-8 text")
        return None
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError):
        check.error("unreadable_table", f"{file_name}: the file is not a valid delimited table")
        return None
    columns = pd.Index(header)
    if columns.has_duplicates:
        repeated = columns[columns.duplicated()].unique()
        check.error(
            "duplicate_columns", f"{file_name}: repeated columns: {examples(list(repeated))}"
        )
        return None
    if not isinstance(table.index, pd.RangeIndex):
        check.error("ragged_table", f"{file_name}: rows have more cells than the header")
        return None
    if table.empty or len(header) < 2:
        check.error("empty_table", f"{file_name}: the table has no data")
        return None
    return table


def _index_by(
    table: pd.DataFrame, column: str, file_name: str, check: ExpressionCheck
) -> pd.DataFrame | None:
    """Only if the column is unique and never empty."""
    identifiers = table[column]
    if identifiers.isna().any():
        check.error("missing_identifiers", f"{file_name}: empty or NA identifiers in {column!r}")
        return None
    indexed = table.drop(columns=column)
    indexed.index = pd.Index(identifiers.astype(str), name=column)
    if indexed.index.has_duplicates:
        repeated = indexed.index[indexed.index.duplicated()].unique()
        check.error("duplicate_identifiers", f"{file_name}: repeated: {examples(list(repeated))}")
        return None
    return indexed


def _read_matrix(
    path: Path, file_name: str, measurement: Measurement, check: ExpressionCheck
) -> pd.DataFrame | None:
    table = _read_table(path, file_name, check, as_text=False)
    if table is None:
        return None
    matrix = _index_by(table, str(table.columns[0]), file_name, check)
    if matrix is None:
        return None
    numeric = [pd.api.types.is_numeric_dtype(kind) for kind in matrix.dtypes]
    boolean = [pd.api.types.is_bool_dtype(kind) for kind in matrix.dtypes]
    usable = np.array(numeric) & ~np.array(boolean)
    if not usable.all():
        offenders = matrix.columns[~usable]
        check.error("non_numeric", f"{file_name}: non-numeric columns: {examples(list(offenders))}")
        return None
    # One contiguous block is far faster to process than one block per column.
    matrix = pd.DataFrame(matrix.to_numpy(dtype=float), matrix.index, matrix.columns)
    if measurement.orientation is Orientation.FEATURES_BY_SAMPLES:
        matrix = matrix.T
    matrix.index.name, matrix.columns.name = "sample_id", "feature_id"
    return matrix


def _check_values(matrix: pd.DataFrame, scale: ValueScale, check: ExpressionCheck) -> None:
    values = matrix.to_numpy()
    if np.isinf(values).any():
        check.error("infinite_values", "The expression matrix contains infinite values")
        return
    present = values[~np.isnan(values)]
    if not present.size:
        check.error("no_values", "The expression matrix contains only missing values")
        return
    if scale is not ValueScale.LOG2 and (present < 0).any():
        check.error("negative_values", f"Negative values are impossible on the {scale} scale")
    if scale is ValueScale.COUNTS and (present != np.floor(present)).any():
        check.error("fractional_counts", "Counts must be whole numbers")
    if scale is ValueScale.LOG2 and present.max() > _MAX_PLAUSIBLE_LOG2:
        check.error(
            "implausible_log2",
            f"Values above {_MAX_PLAUSIBLE_LOG2} are implausible as log2; check value_scale",
        )
    if present.size < values.size:
        check.warn("missing_values", f"{1 - present.size / values.size:.2%} of values are missing")
    if np.isnan(values).all(axis=0).any():
        check.warn("empty_features", "Some features have no values at all")
    if np.isnan(values).all(axis=1).any():
        check.error("empty_samples", "Some samples have no values at all")


def _align(
    matrix: pd.DataFrame, metadata: pd.DataFrame, check: ExpressionCheck
) -> ExpressionData | None:
    absent = matrix.index.difference(metadata.index)
    if len(absent):
        check.error(
            "samples_without_metadata", f"Samples without metadata: {examples(list(absent))}"
        )
        if len(absent) == len(matrix):
            check.error("orientation", "No sample matches the metadata; check the orientation")
        return None
    unused = metadata.index.difference(matrix.index)
    if len(unused):
        check.warn("metadata_without_samples", f"Ignored metadata rows: {examples(list(unused))}")
    return ExpressionData(matrix, metadata.loc[matrix.index])


def _check_columns(
    metadata: pd.DataFrame, columns: MetadataColumns, check: ExpressionCheck
) -> None:
    for role, name in (("subject_id", columns.subject_id), ("batch", columns.batch)):
        if name is None:
            continue
        if name not in metadata.columns:
            check.error("missing_column", f"The {role} column {name!r} is not in the metadata")
        elif metadata[name].isna().any():
            check.error("missing_identifiers", f"The {role} column {name!r} has empty cells")


def check_expression(manifest: DatasetManifest, paths: Mapping[str, Path]) -> ExpressionCheck:
    check = ExpressionCheck()
    measurement, columns = manifest.measurement, manifest.metadata_columns
    if measurement is None or columns is None:
        raise InvalidInputError("The dataset has no matrix to read")

    matrix_name = manifest.file(MATRIX_ROLE[manifest.biology.modality]).name
    metadata_name = manifest.file(FileRole.SAMPLE_METADATA).name
    matrix = _read_matrix(paths[matrix_name], matrix_name, measurement, check)
    table = _read_table(paths[metadata_name], metadata_name, check, as_text=True)
    metadata = None
    if table is not None:
        if columns.sample_id in table.columns:
            metadata = _index_by(table, columns.sample_id, metadata_name, check)
        else:
            check.error("missing_column", f"{metadata_name}: no column {columns.sample_id!r}")
    if matrix is not None:
        _check_values(matrix, measurement.value_scale, check)
    if metadata is not None:
        _check_columns(metadata, columns, check)
    if matrix is None or metadata is None:
        return check

    data = _align(matrix, metadata, check)
    declared = manifest.study.sample_count
    if declared is not None and declared != len(matrix):
        check.error("sample_count", f"Manifest declares {declared} samples, found {len(matrix)}")
    check.summary = ExpressionSummary(
        sample_count=len(matrix),
        feature_count=matrix.shape[1],
        missing_fraction=float(np.isnan(matrix.to_numpy()).mean()),
        metadata_columns=[str(name) for name in metadata.columns],
    )
    if not check.errors:
        check.data = data
    return check


def load_expression(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> ExpressionData:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_expression(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "The dataset failed validation", [issue.model_dump() for issue in check.errors]
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data
