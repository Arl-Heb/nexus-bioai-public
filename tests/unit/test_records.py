"""Literature record validation: what is accepted, refused and only warned about."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nexus.core.errors import InvalidInputError
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Modality,
    Source,
    Study,
)
from nexus.datasets.records import RecordCheck, check_records, load_records

HEADER = "record_id,title,source,year\n"


def manifest(name: str = "x.csv", sample_count: int | None = None) -> DatasetManifest:
    return DatasetManifest(
        dataset_id="records-test",
        name="Record table under test",
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Test fixture"),
        biology=Biology(organism="not applicable", modality=Modality.LITERATURE),
        study=Study(design="Fixture", sample_count=sample_count),
        files=[ManifestFile(name=name, role=FileRole.RECORD_TABLE)],
    )


def check(tmp_path: Path, content: str | bytes, **changes: object) -> RecordCheck:
    name = str(changes.get("name", "x.csv"))
    path = tmp_path / "data"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    count = changes.get("sample_count")
    return check_records(manifest(name, count if isinstance(count, int) else None), {name: path})


def test_rows_are_parsed_with_their_optional_fields(tmp_path: Path) -> None:
    content = (
        "record_id,title,source,year,journal,authors,doi,abstract,keywords,url\n"
        "1,First title,PubMed,2020,A Journal,Smith J; Jones A,10.1/x,An abstract,one; two,"
        "https://example.org/1\n"
    )
    result = check(tmp_path, content)
    assert result.data is not None
    record = result.data[0]
    assert (record.record_id, record.year, record.journal) == ("1", 2020, "A Journal")
    assert record.authors == ("Smith J", "Jones A")
    assert record.keywords == ("one", "two")
    assert record.text == "First title An abstract"
    assert result.summary is not None
    assert (result.summary.record_count, result.summary.with_abstract) == (1, 1)
    assert result.summary.sources == ["PubMed"]


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "unreadable_table"),
        (HEADER, "empty_table"),
        ("title,source,year\nx,PubMed,2020\n", "missing_column"),
        (HEADER + "1,A title,PubMed,not-a-year\n", "invalid_year"),
        (HEADER + "1,A title,PubMed,1500\n", "invalid_year"),
        (HEADER + "1,A title,PubMed,2020\n1,Another,PubMed,2021\n", "duplicate_identifiers"),
        (HEADER + ",A title,PubMed,2020\n", "missing_identifiers"),
        (HEADER + "1,,PubMed,2020\n", "missing_titles"),
        (HEADER + "1,A title,,2020\n", "missing_source"),
        (b"record_id,title,source,year\n1,\xff\xfe,PubMed,2020\n", "not_utf8"),
    ],
)
def test_defects_are_errors(tmp_path: Path, content: str | bytes, code: str) -> None:
    result = check(tmp_path, content)
    assert code in {issue.code for issue in result.errors}
    assert result.data is None


def test_a_year_in_the_future_is_refused_but_next_year_is_not(tmp_path: Path) -> None:
    year = datetime.now(UTC).year
    assert check(tmp_path, HEADER + f"1,A title,PubMed,{year + 1}\n").data is not None
    assert check(tmp_path, HEADER + f"1,A title,PubMed,{year + 2}\n").data is None


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (HEADER + "1,Same title,PubMed,2020\n2,same TITLE,PubMed,2021\n", "duplicate_titles"),
        (
            "record_id,title,source,year,doi\n1,A,PubMed,2020,10.1/x\n2,B,PubMed,2021,10.1/X\n",
            "duplicate_dois",
        ),
        (HEADER + "1,A title,PubMed,2020\n", "missing_abstracts"),
    ],
)
def test_suspicious_rows_are_warnings(tmp_path: Path, content: str, code: str) -> None:
    result = check(tmp_path, content)
    assert code in {issue.code for issue in result.issues}
    assert not result.errors
    assert result.data is not None


def test_only_csv_and_tsv_are_read(tmp_path: Path) -> None:
    result = check(tmp_path, HEADER + "1,A title,PubMed,2020\n", name="x.xml")
    assert [issue.code for issue in result.errors] == ["unsupported_format"]


def test_a_declared_count_must_match(tmp_path: Path) -> None:
    result = check(tmp_path, HEADER + "1,A title,PubMed,2020\n", sample_count=2)
    assert [issue.code for issue in result.errors] == ["sample_count"]


def test_loading_a_broken_table_raises(tmp_path: Path) -> None:
    path = tmp_path / "data"
    path.write_text(HEADER + "1,A title,PubMed,nonsense\n", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        load_records(manifest(), {"x.csv": path})
