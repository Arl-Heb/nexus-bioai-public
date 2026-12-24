"""Collapsing a matrix onto the genes a platform's annotation names."""

from pathlib import Path

import pandas as pd
import pytest

from nexus.core.errors import InvalidInputError
from nexus.datasets.features import ENTREZ_COLUMN, read_annotation, to_genes


def write(directory: Path, text: str) -> Path:
    path = directory / "features.csv"
    path.write_text(text, encoding="utf-8")
    return path


def matrix() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "probe_a": [1.0, 3.0],
            "probe_b": [3.0, 5.0],
            "probe_c": [10.0, 10.0],
            "probe_d": [7.0, 7.0],
            "probe_e": [2.0, 2.0],
        },
        index=["sample_1", "sample_2"],
    )


ANNOTATION = {
    "probe_a": "AAA",
    "probe_b": "AAA",
    "probe_c": "BBB",
    "probe_d": "",
    "probe_e": "CCC///DDD",
}


def test_an_annotation_is_read_as_written(tmp_path: Path) -> None:
    assert read_annotation(write(tmp_path, "feature_id,gene_symbol\nx,GENE\ny,\n")) == {
        "x": "GENE",
        "y": "",
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("gene_symbol\nGENE\n", "feature_id"),
        ("feature_id\nx\n", "gene_symbol"),
        ("feature_id,gene_symbol\nx,A\nx,B\n", "appears twice"),
        ("feature_id,gene_symbol\n", "no features"),
    ],
)
def test_an_unusable_annotation_is_explained(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        read_annotation(write(tmp_path, text))


def test_the_features_of_a_gene_become_its_median() -> None:
    genes = to_genes(matrix(), ANNOTATION)
    assert list(genes.values.columns) == ["AAA", "BBB"]
    assert genes.values.loc["sample_1", "AAA"] == pytest.approx(2.0)
    assert genes.values.loc["sample_2", "AAA"] == pytest.approx(4.0)
    assert genes.values.loc["sample_1", "BBB"] == pytest.approx(10.0)


def test_what_the_collapse_left_out_is_reported() -> None:
    aggregation = to_genes(matrix(), ANNOTATION).aggregation
    assert aggregation.genes == 2
    assert aggregation.features_used == 3
    assert aggregation.features_without_gene == 1
    assert aggregation.features_with_several_genes == 1
    assert aggregation.features_per_gene_maximum == 2


def test_a_feature_the_annotation_does_not_mention_is_left_out() -> None:
    aggregation = to_genes(matrix(), {"probe_a": "AAA"}).aggregation
    assert aggregation.genes == 1
    assert aggregation.features_without_gene == 4


def test_an_annotation_for_another_platform_is_refused() -> None:
    with pytest.raises(InvalidInputError, match="another platform"):
        to_genes(matrix(), {"other_probe": "AAA"})


def test_an_annotation_can_be_read_by_its_entrez_column(tmp_path: Path) -> None:
    path = write(tmp_path, "feature_id,gene_symbol,gene_id\nx,AAA,1\ny,BBB,\n")
    assert read_annotation(path, ENTREZ_COLUMN) == {"x": "1", "y": ""}
    assert read_annotation(path) == {"x": "AAA", "y": "BBB"}


def test_an_annotation_fetched_before_entrez_ids_says_to_fetch_it_again(tmp_path: Path) -> None:
    path = write(tmp_path, "feature_id,gene_symbol\nx,AAA\n")
    with pytest.raises(InvalidInputError, match="fetched again"):
        read_annotation(path, ENTREZ_COLUMN)


def test_collapsing_onto_ids_names_the_identifier_it_used() -> None:
    values = pd.DataFrame(
        [[1.0, 3.0, 10.0], [2.0, 4.0, 20.0]], columns=["probe_a", "probe_b", "probe_c"]
    )
    matrix = to_genes(values, {"probe_a": "1", "probe_b": "1", "probe_c": "2"}, ENTREZ_COLUMN)
    assert list(matrix.values.columns) == ["1", "2"]
    assert matrix.values.columns.name == ENTREZ_COLUMN
    assert matrix.values["1"].to_list() == [2.0, 3.0]
    assert "each gene_id" in matrix.aggregation.method
