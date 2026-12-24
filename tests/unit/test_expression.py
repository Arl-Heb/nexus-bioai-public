from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from nexus.datasets.expression import ExpressionCheck, check_expression
from nexus.datasets.manifest import (
    DatasetManifest,
    Measurement,
    Orientation,
    ValueScale,
)
from nexus.datasets.synthetic import SyntheticDataset

Check = Callable[..., ExpressionCheck]

METADATA = "sample_id,subject_id,condition,batch\nS1,P1,case,B1\nS2,P2,control,B1\n"


@pytest.fixture
def check(tmp_path: Path, small_dataset: SyntheticDataset) -> Check:
    def run(
        matrix: str | bytes,
        metadata: str = METADATA,
        scale: ValueScale = ValueScale.COUNTS,
        orientation: Orientation = Orientation.SAMPLES_BY_FEATURES,
        samples: int | None = None,
        file_name: str = "matrix.csv",
    ) -> ExpressionCheck:
        original = small_dataset.manifest
        manifest: DatasetManifest = original.model_copy(
            update={
                "study": original.study.model_copy(update={"sample_count": samples}),
                "measurement": Measurement(orientation=orientation, value_scale=scale),
                "files": [
                    original.files[0].model_copy(update={"name": file_name}),
                    original.files[1],
                ],
            }
        )
        paths = {
            manifest.files[0].name: tmp_path / "a",
            manifest.files[1].name: tmp_path / "b",
        }
        content = matrix if isinstance(matrix, bytes) else matrix.encode()
        (tmp_path / "a").write_bytes(content)
        (tmp_path / "b").write_text(metadata, encoding="utf-8")
        return check_expression(manifest, paths)

    return run


def codes(result: ExpressionCheck) -> set[str]:
    return {issue.code for issue in result.issues}


def test_valid_data_is_aligned_to_the_matrix(check: Check) -> None:
    result = check("id,g1,g2\nS2,1,2\nS1,3,4\n")
    assert result.issues == []
    assert result.data is not None
    assert result.summary is not None
    assert list(result.data.metadata["condition"]) == ["control", "case"]
    assert result.summary.feature_count == 2


def test_features_by_samples_is_transposed(check: Check) -> None:
    result = check("gene,S1,S2\ng1,1,2\ng2,3,4\n", orientation=Orientation.FEATURES_BY_SAMPLES)
    assert result.data is not None
    assert result.data.values.loc["S1", "g2"] == 3


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        ("", "unreadable_table"),
        ("id,g1\n", "empty_table"),
        ("id\nS1\nS2\n", "empty_table"),
        (b"\xff\xfe\x00bad", "not_utf8"),
        ("id,g1,g1\nS1,1,2\nS2,3,4\n", "duplicate_columns"),
        ("id,g1\nS1,1,2\nS2,3,4\n", "ragged_table"),
        ("id,g1\nS1,1\nS2,3,4,5\n", "unreadable_table"),
        ("id,g1\nS1,1\nS1,3\n", "duplicate_identifiers"),
        ("id,g1\nS1,1\n,3\n", "missing_identifiers"),
        ("id,g1\nS1,1\nS2,high\n", "non_numeric"),
        ("id,g1\nS1,True\nS2,False\n", "non_numeric"),
        ("id,g1\nS1,1\nS2,inf\n", "infinite_values"),
        ("id,g1\nS1,1\nS2,-1\n", "negative_values"),
        ("id,g1\nS1,1\nS2,1.5\n", "fractional_counts"),
        ("id,g1\nS1,\nS2,\n", "no_values"),
        ("id,g1,g2\nS1,1,2\nS2,,\n", "empty_samples"),
        ("id,g1\nS1,1\nS9,1\n", "samples_without_metadata"),
        ("id,S1,S2\ng1,1,2\ng2,3,4\n", "orientation"),
    ],
)
def test_defects_are_errors(check: Check, matrix: str | bytes, expected: str) -> None:
    result = check(matrix)
    assert expected in {issue.code for issue in result.errors}
    assert result.data is None


def test_log2_scale_catches_undeclared_raw_values(check: Check) -> None:
    matrix = "id,g1\nS1,-1.5\nS2,5000\n"
    assert codes(check(matrix, scale=ValueScale.LOG2)) == {"implausible_log2"}


def test_missing_values_are_a_warning(check: Check) -> None:
    result = check("id,g1,g2\nS1,1,\nS2,3,\n")
    assert codes(result) == {"missing_values", "empty_features"}
    assert result.data is not None
    assert np.isnan(result.data.values["g2"].to_numpy()).all()


def test_metadata_defects(check: Check) -> None:
    matrix = "id,g1\nS1,1\nS2,3\n"
    assert codes(check(matrix, metadata="name,condition\nS1,case\n")) == {"missing_column"}
    without_batch = "sample_id,subject_id,condition\nS1,P1,case\nS2,P2,control\n"
    assert codes(check(matrix, metadata=without_batch)) == {"missing_column"}
    blank_subject = METADATA.replace("P1", "")
    assert codes(check(matrix, metadata=blank_subject)) == {"missing_identifiers"}
    extra = METADATA + "S3,P3,case,B1\n"
    assert codes(check(matrix, metadata=extra)) == {"metadata_without_samples"}


def test_declared_sample_count_and_format_are_checked(check: Check) -> None:
    matrix = "id,g1\nS1,1\nS2,3\n"
    assert codes(check(matrix, samples=5)) == {"sample_count"}
    assert codes(check(matrix, file_name="matrix.pkl")) == {"unsupported_format"}
    assert check(matrix.replace(",", "\t"), file_name="matrix.tsv").issues == []
