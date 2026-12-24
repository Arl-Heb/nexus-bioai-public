"""GEO connector against a fake archive. The accessions and values are made up."""

import gzip
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from nexus.connectors.geo import (
    LICENCE,
    MATRIX_NAME,
    MAX_DOWNLOAD_BYTES,
    METADATA_NAME,
    GeoQuery,
    annotation_url,
    column_name,
    fetch,
    matrix_url,
    range_directory,
)
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.expression import load_expression
from nexus.datasets.manifest import FileRole, Modality, Orientation, ValueScale

HEADER = """!Series_title\t"A fictional study of nothing"
!Series_geo_accession\t"GSE999001"
!Series_summary\t"Values that measure nothing, written for a test."
!Series_overall_design\t"Four samples, two of each group."
!Series_type\t"Expression profiling by array"
!Series_contributor\t"Ada,,Lovelace"
!Series_contributor\t"Alan,,Turing"
!Series_platform_id\t"GPL99999"
!Sample_title\t"treated rep1"\t"treated rep2"\t"control rep1"\t"control rep2"
!Sample_geo_accession\t"GSM9000001"\t"GSM9000002"\t"GSM9000003"\t"GSM9000004"
!Sample_source_name_ch1\t"Treated cells"\t"Treated cells"\t"Control cells"\t"Control cells"
!Sample_organism_ch1\t"Homo sapiens"\t"Homo sapiens"\t"Homo sapiens"\t"Homo sapiens"
!Sample_characteristics_ch1\t"group: treated"\t"group: treated"\t"group: control"\t"group: control"
!Sample_characteristics_ch1\t"donor id: D1"\t"donor id: D2"\t"donor id: D1"\t"donor id: D2"
!Sample_characteristics_ch1\t"age: 40"\t"age: 41"\t""\t"age: 41"
{consent}
"""
CONSENT = "\t".join(["!Sample_growth_protocol_ch1"] + ['"Donors gave informed consent."'] * 4)
HEADER = HEADER.format(consent=CONSENT)
TABLE = """!series_matrix_table_begin
"ID_REF"\t"GSM9000001"\t"GSM9000002"\t"GSM9000003"\t"GSM9000004"
"PROBE_1"\t7.1\t7.3\t4.2\t4.4
"PROBE_2"\t5.0\t5.2\t5.1\t5.3
"PROBE_3"\t9.4\t9.1\t2.2\t2.6
!series_matrix_table_end
"""


ANNOTATION = """^Annotation
!Annotation_date = Jan 01 2020
!Annotation_platform = GPL99999
!platform_table_begin
ID\tGene title\tGene symbol\tGene ID
PROBE_1\tthe first fictional gene\tAAA\t1
PROBE_2\tthe second\tAAA\t1
PROBE_3\tone probe, two genes\tBBB///CCC\t2///3
!platform_table_end
"""


def archive(
    seen: list[httpx.Request],
    *,
    document: str | None = None,
    status: int = 200,
    annotation: str | None = ANNOTATION,
    annotation_status: int = 200,
) -> httpx.Client:
    body = HEADER + TABLE if document is None else document

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "/annot/" in request.url.path:
            if annotation_status != 200 or annotation is None:
                return httpx.Response(annotation_status if annotation else 404)
            return httpx.Response(200, content=gzip.compress(annotation.encode("utf-8")))
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, content=gzip.compress(body.encode("utf-8")))

    return httpx.Client(transport=httpx.MockTransport(handle))


def run(seen: list[httpx.Request] | None = None, **changes: Any) -> Any:
    arguments: dict[str, Any] = {"series_id": "GSE999001", "value_scale": "log2"}
    archive_arguments = {
        name: changes.pop(name)
        for name in ("document", "status", "annotation", "annotation_status")
        if name in changes
    }
    with archive(seen if seen is not None else [], **archive_arguments) as client:
        return fetch(GeoQuery(**{**arguments, **changes}), client)


@pytest.mark.parametrize(
    ("series_id", "directory"),
    [("GSE121812", "GSE121nnn"), ("GSE1000", "GSE1nnn"), ("GSE999", "GSEnnn")],
)
def test_a_series_is_looked_for_where_the_archive_keeps_it(series_id: str, directory: str) -> None:
    assert range_directory(series_id) == directory
    assert matrix_url(series_id).endswith(
        f"/{directory}/{series_id}/matrix/{series_id}_series_matrix.txt.gz"
    )


def test_a_series_on_several_platforms_is_asked_for_by_platform() -> None:
    url = matrix_url("GSE1000", platform="GPL570")
    assert url.endswith("/GSE1000/matrix/GSE1000-GPL570_series_matrix.txt.gz")


def test_the_values_and_the_sample_table_are_separated() -> None:
    result = run()
    # The value table is kept exactly as the file carried it, features in rows.
    assert result.matrix.splitlines()[0].startswith('"ID_REF"')
    assert len(result.matrix.splitlines()) == 4
    assert result.sample_columns == [
        "sample_id",
        "title",
        "source_name",
        "group",
        "donor_id",
        "age",
    ]
    assert result.samples[0] == {
        "sample_id": "GSM9000001",
        "title": "treated rep1",
        "source_name": "Treated cells",
        "group": "treated",
        "donor_id": "D1",
        "age": "40",
    }
    # A characteristic the submitters left out of one sample is empty, not guessed at.
    assert result.samples[2]["age"] == ""


def test_the_manifest_records_the_scale_the_caller_stated_and_the_terms() -> None:
    manifest = run().manifest
    assert manifest.access.license_or_terms == LICENCE
    assert manifest.biology.modality is Modality.TRANSCRIPTOMICS
    assert manifest.biology.organism == "Homo sapiens"
    assert manifest.measurement is not None
    assert manifest.measurement.value_scale is ValueScale.LOG2
    assert manifest.measurement.orientation is Orientation.FEATURES_BY_SAMPLES
    assert manifest.metadata_columns is not None
    assert manifest.metadata_columns.sample_id == "sample_id"
    assert manifest.metadata_columns.subject_id is None
    assert [file.role for file in manifest.files] == [
        FileRole.EXPRESSION_MATRIX,
        FileRole.SAMPLE_METADATA,
    ]
    assert manifest.study.design == "Four samples, two of each group."
    assert manifest.study.sample_count == 4


def test_the_description_names_the_contributors_and_the_consent_statement() -> None:
    description = run().manifest.description
    assert "Contributed by Ada Lovelace, Alan Turing" in description
    assert "4 samples by 3 features" in description
    assert "stated by whoever fetched the study to be on the log2 scale" in description
    assert "Donors gave informed consent." in description


def test_a_subject_column_the_submitters_recorded_is_carried_into_the_manifest() -> None:
    manifest = run(subject_column="donor_id").manifest
    assert manifest.metadata_columns is not None
    assert manifest.metadata_columns.subject_id == "donor_id"


def test_a_subject_column_the_study_does_not_have_is_refused() -> None:
    with pytest.raises(ToolUnavailableError, match="records no characteristic 'patient'"):
        run(subject_column="patient")


def test_what_was_written_can_be_read_as_an_expression_dataset(tmp_path: Path) -> None:
    result = run()
    result.write(tmp_path)
    data = load_expression(
        result.manifest,
        {MATRIX_NAME: tmp_path / MATRIX_NAME, METADATA_NAME: tmp_path / METADATA_NAME},
    )
    # The loader orients the matrix as samples by features, whichever way the file holds it.
    assert data.values.shape == (4, 3)
    # The loader indexes both tables by the sample identifier the manifest names.
    assert list(data.metadata.index) == [
        "GSM9000001",
        "GSM9000002",
        "GSM9000003",
        "GSM9000004",
    ]
    assert list(data.metadata["group"]) == ["treated", "treated", "control", "control"]
    written = pd.read_csv(tmp_path / METADATA_NAME, dtype=str, keep_default_na=False)
    assert list(written["group"]) == ["treated", "treated", "control", "control"]


GAPPED = """!series_matrix_table_begin
"ID_REF"\t"GSM9000001"\t"GSM9000002"\t"GSM9000003"\t"GSM9000004"
"PROBE_1"\t7.1\t\t4.2\t4.4
"PROBE_2"\t5.0\t\t5.1\t5.3
"PROBE_3"\t9.4\t\t2.2\t2.6
!series_matrix_table_end
"""


def test_a_sample_the_table_holds_no_value_for_is_left_out() -> None:
    """GEO lists a sample in the header even where the table is empty for it, which happens when
    the sample was measured on another platform of the same series."""
    result = run(document=HEADER + GAPPED)
    assert result.samples_without_values == ("GSM9000002",)
    assert [row["sample_id"] for row in result.samples] == [
        "GSM9000001",
        "GSM9000003",
        "GSM9000004",
    ]
    # The column is gone from the value table too, not left empty in it.
    assert '"GSM9000002"' not in result.matrix
    assert result.matrix.splitlines()[1].split("\t") == ['"PROBE_1"', "7.1", "4.2", "4.4"]
    assert result.manifest.study.sample_count == 3
    assert "1 samples named in the header were left out" in result.manifest.description


def test_a_table_that_is_empty_for_every_sample_is_refused() -> None:
    empty = """!series_matrix_table_begin
"ID_REF"\t"GSM9000001"\t"GSM9000002"
"PROBE_1"\t\t
"PROBE_2"\t\t
!series_matrix_table_end
"""
    with pytest.raises(ToolUnavailableError, match="empty for every sample"):
        run(document=HEADER + empty)


def test_a_series_with_no_value_table_is_refused() -> None:
    with pytest.raises(ToolUnavailableError, match="no value table"):
        run(document=HEADER)


def test_a_table_with_no_features_is_refused() -> None:
    header_only = (
        HEADER + '!series_matrix_table_begin\n"ID_REF"\t"GSM9000001"\n!series_matrix_table_end\n'
    )
    with pytest.raises(ToolUnavailableError, match="no features"):
        run(document=header_only)


def test_a_series_that_names_no_samples_is_refused() -> None:
    without = "\n".join(
        line for line in (HEADER + TABLE).splitlines() if "Sample_geo_accession" not in line
    )
    with pytest.raises(ToolUnavailableError, match="names no samples"):
        run(document=without)


def test_a_missing_series_says_that_a_platform_may_be_needed() -> None:
    with pytest.raises(ToolUnavailableError, match="needs the platform to be named"):
        run(status=404)


def test_a_server_failure_is_reported_as_the_tool_being_unavailable() -> None:
    with pytest.raises(ToolUnavailableError, match="HTTP 500"):
        run(status=500)


def test_a_body_that_is_not_gzip_is_reported() -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not gzip at all")

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        pytest.raises(ToolUnavailableError, match="could not be expanded"),
    ):
        fetch(GeoQuery(series_id="GSE999001", value_scale="log2"), client)


def test_a_download_larger_than_the_connector_accepts_is_refused() -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (MAX_DOWNLOAD_BYTES + 1))

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        pytest.raises(ToolUnavailableError, match="more than"),
    ):
        fetch(GeoQuery(series_id="GSE999001", value_scale="log2"), client)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("tissue type", "tissue_type"),
        ("HCV infection", "hcv_infection"),
        ("zip/postal code", "zip_postal_code"),
        ("  ", "characteristic"),
    ],
)
def test_a_characteristic_becomes_a_column_name(written: str, expected: str) -> None:
    assert column_name(written) == expected


@pytest.mark.parametrize(
    "arguments",
    [
        {"series_id": "GDS1234", "value_scale": "log2"},
        {"series_id": "GSE999001"},
        {"series_id": "GSE999001", "value_scale": "intensity"},
        {"series_id": "GSE999001", "value_scale": "log2", "platform": "570"},
    ],
)
def test_a_query_that_cannot_be_served_is_refused_before_any_request(
    arguments: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        GeoQuery(**arguments)


def test_gene_symbols_are_read_from_the_platforms_own_annotation() -> None:
    seen: list[httpx.Request] = []
    result = run(seen, gene_symbols=True)
    assert [request.url.path.split("/")[-1] for request in seen] == [
        "GSE999001_series_matrix.txt.gz",
        "GPL99999.annot.gz",
    ]
    assert result.annotation == (
        ("PROBE_1", "AAA", "1"),
        ("PROBE_2", "AAA", "1"),
        ("PROBE_3", "BBB///CCC", "2///3"),
    )
    assert "GPL99999 annotation of Jan 01 2020" in result.manifest.description


def test_the_annotation_is_written_beside_the_matrix(tmp_path: Path) -> None:
    result = run(gene_symbols=True)
    result.write(tmp_path)
    assert (tmp_path / "features.csv").read_text(encoding="utf-8").splitlines() == [
        "feature_id,gene_symbol,gene_id",
        "PROBE_1,AAA,1",
        "PROBE_2,AAA,1",
        "PROBE_3,BBB///CCC,2///3",
    ]
    roles = {file.role for file in result.manifest.files}
    assert FileRole.FEATURE_ANNOTATION in roles
    load_expression(
        result.manifest, {file.name: tmp_path / file.name for file in result.manifest.files}
    )


def test_no_annotation_is_written_unless_it_was_asked_for(tmp_path: Path) -> None:
    result = run()
    result.write(tmp_path)
    assert result.annotation is None
    assert not (tmp_path / "features.csv").exists()
    assert FileRole.FEATURE_ANNOTATION not in {file.role for file in result.manifest.files}


def test_a_platform_geo_has_not_annotated_is_explained() -> None:
    with pytest.raises(ToolUnavailableError, match="publishes no gene annotation"):
        run(gene_symbols=True, annotation=None)


def test_an_annotation_without_a_gene_column_is_refused() -> None:
    annotation = "!platform_table_begin\nID\tSPOT_ID\nPROBE_1\tx\n!platform_table_end\n"
    with pytest.raises(ToolUnavailableError, match="no Gene symbol column"):
        run(gene_symbols=True, annotation=annotation)


def test_an_empty_annotation_is_refused() -> None:
    annotation = "!platform_table_begin\nID\tGene symbol\n!platform_table_end\n"
    with pytest.raises(ToolUnavailableError, match="holds no features"):
        run(gene_symbols=True, annotation=annotation)


def test_a_series_on_several_platforms_cannot_pick_an_annotation_itself() -> None:
    document = (
        HEADER.replace(
            '!Series_platform_id\t"GPL99999"',
            '!Series_platform_id\t"GPL99999"\n!Series_platform_id\t"GPL99998"',
        )
        + TABLE
    )
    with pytest.raises(ToolUnavailableError, match="names 2 platforms"):
        run(gene_symbols=True, document=document)


@pytest.mark.parametrize(
    ("platform_id", "directory"),
    [("GPL570", "GPLnnn"), ("GPL13497", "GPL13nnn")],
)
def test_an_annotation_is_looked_for_where_the_archive_keeps_it(
    platform_id: str, directory: str
) -> None:
    assert annotation_url(platform_id).endswith(
        f"/{directory}/{platform_id}/annot/{platform_id}.annot.gz"
    )


def test_an_annotation_whose_entrez_column_is_empty_still_reads() -> None:
    """A platform that names genes but no ids is still usable by symbol."""
    annotation = (
        "!Annotation_date = Jan 01 2020\n"
        "!platform_table_begin\n"
        "ID\tGene symbol\tGene ID\n"
        "PROBE_1\tAAA\t\n"
        "!platform_table_end\n"
    )
    result = run(gene_symbols=True, annotation=annotation)
    assert result.annotation is not None
    assert result.annotation[0] == ("PROBE_1", "AAA", "")


def test_an_annotation_without_an_entrez_column_gives_empty_ids() -> None:
    annotation = "!platform_table_begin\nID\tGene symbol\nPROBE_1\tAAA\n!platform_table_end\n"
    result = run(gene_symbols=True, annotation=annotation)
    # The matrix holds three probes; the two the annotation omits carry neither name nor id.
    assert result.annotation == (
        ("PROBE_1", "AAA", ""),
        ("PROBE_2", "", ""),
        ("PROBE_3", "", ""),
    )
