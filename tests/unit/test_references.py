"""BibTeX and RIS parsing. All the entries are made up."""

from pathlib import Path

import pytest

from nexus.core.errors import InvalidInputError
from nexus.datasets.records import load_records
from nexus.datasets.references import (
    TABLE_NAME,
    import_references,
    read_bibtex,
    read_ris,
    unescape,
)

BIB = """
@article{one2020,
  title = {Gut microbiota and {Helicobacter} pylori},
  author = {Smith, Jane A. and Doe, John and M{\\"u}ller, Anna},
  journal = {Journal of Microbiology},
  year = {2020},
  doi = {10.1234/jmicro.2020.5},
  abstract = {We studied the stomach.},
  keywords = {microbiome; stomach}
}

@inproceedings{two2021,
  title = "Deep learning for folding",
  author = "Jones, B. and Patel, C.",
  booktitle = "Proceedings of Something",
  year = "2021",
  url = "https://doi.org/10.5555/abc.2021.77"
}

@article{nothing2019,
  title = {A paper with no identifier},
  author = {Nobody, A},
  year = {2019}
}
"""

RIS = """TY  - JOUR
TI  - Eradication and risk
AU  - Lee, Yi-Chia
AU  - Chiang, Tsung-Hsien
JO  - Gastroenterology
PY  - 2016/08/15/
DO  - 10.1053/j.gastro.2016.06.001
AB  - An abstract that continues
      on the next line.
KW  - Helicobacter pylori
KW  - gastric cancer
UR  - https://example.org/article
ER  -

TY  - JOUR
T1  - Known only by its PubMed number
AU  - Someone, A
JF  - Nature
Y1  - 2021///
AN  - PMID: 34567890
ER  -

TY  - BOOK
TI  - A book with no identifier
PY  - 1999
ER  -
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_bibtex_entries_are_read_with_their_fields(tmp_path: Path) -> None:
    entries = read_bibtex(BIB)
    assert [entry["key"] for entry in entries] == ["one2020", "two2021", "nothing2019"]
    assert entries[0]["authors"] == ["Smith, Jane A.", "Doe, John", 'M{\\"u}ller, Anna']
    assert entries[0]["keywords"] == ["microbiome", "stomach"]
    assert entries[1]["kind"] == "inproceedings"


def test_bibtex_becomes_the_record_table(tmp_path: Path) -> None:
    imported = import_references(write(tmp_path, "library.bib", BIB), "reading-list")
    assert list(imported.table["record_id"]) == ["10.1234/jmicro.2020.5", "10.5555/abc.2021.77"]
    first = imported.table.iloc[0]
    assert first["title"] == "Gut microbiota and Helicobacter pylori"
    assert first["authors"] == "Smith, Jane A.; Doe, John; Müller, Anna"
    assert first["journal"] == "Journal of Microbiology"
    assert int(first["year"]) == 2020
    # The second entry states its DOI only inside a URL, which is where exports often put it.
    assert imported.table.iloc[1]["doi"] == "10.5555/abc.2021.77"
    assert imported.table.iloc[1]["journal"] == "Proceedings of Something"


def test_an_entry_with_no_identifier_is_left_out_and_counted(tmp_path: Path) -> None:
    imported = import_references(write(tmp_path, "library.bib", BIB), "reading-list")
    assert len(imported.skipped) == 1
    title, reason = imported.skipped[0]
    assert title == "A paper with no identifier"
    assert "cannot be looked up" in reason
    assert "2 of 3 entries were kept" in imported.manifest.description


def test_ris_entries_are_read_with_wrapped_lines(tmp_path: Path) -> None:
    entries = read_ris(RIS)
    assert len(entries) == 3
    assert entries[0]["abstract"] == "An abstract that continues on the next line."
    assert entries[0]["authors"] == ["Lee, Yi-Chia", "Chiang, Tsung-Hsien"]
    assert entries[0]["year"] == "2016/08/15/"


def test_ris_becomes_the_record_table(tmp_path: Path) -> None:
    imported = import_references(write(tmp_path, "library.ris", RIS), "reading-list")
    assert list(imported.table["record_id"]) == ["10.1053/j.gastro.2016.06.001", "34567890"]
    assert list(imported.table["source"]) == ["doi", "pubmed"]
    assert list(imported.table["year"]) == [2016, 2021]
    assert imported.table.iloc[0]["keywords"] == "Helicobacter pylori; gastric cancer"
    assert [title for title, _ in imported.skipped] == ["A book with no identifier"]


def test_the_same_identifier_twice_is_kept_once(tmp_path: Path) -> None:
    doubled = RIS + RIS.split("ER  -")[0] + "ER  -\n"
    imported = import_references(write(tmp_path, "merged.ris", doubled), "reading-list")
    assert list(imported.table["record_id"]).count("10.1053/j.gastro.2016.06.001") == 1
    assert any("appears twice" in reason for _, reason in imported.skipped)


def test_the_written_dataset_loads_as_literature_records(tmp_path: Path) -> None:
    """What the importer writes is what a literature run reads, with nothing in between."""
    imported = import_references(write(tmp_path, "library.bib", BIB), "reading-list")
    output = tmp_path / "dataset"
    imported.write(output)
    records = load_records(imported.manifest, {TABLE_NAME: output / TABLE_NAME})
    assert [record.record_id for record in records] == [
        "10.1234/jmicro.2020.5",
        "10.5555/abc.2021.77",
    ]
    assert records[0].people == ("Smith, Jane A.", "Doe, John", "Müller, Anna")
    assert (output / "manifest.json").exists()


def test_an_empty_or_unreadable_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="no BibTeX entry"):
        import_references(write(tmp_path, "empty.bib", "nothing in here\n"), "x")
    with pytest.raises(InvalidInputError, match="use "):
        import_references(write(tmp_path, "library.json", "{}"), "x")


def test_a_file_where_nothing_can_be_identified_is_refused(tmp_path: Path) -> None:
    text = "@article{a2019,\n title = {A paper},\n year = {2019}\n}\n"
    with pytest.raises(InvalidInputError, match="none can be registered"):
        import_references(write(tmp_path, "library.bib", text), "x")


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ('M{\\"u}ller', "Müller"),
        ("Jos\\'e", "José"),
        ("Fran\\c{c}ois", "François"),
        ("Bj{\\o}rk", "Bjørk"),
        ("Smith \\& Jones", "Smith & Jones"),
        ("{PCR} of {DNA}", "PCR of DNA"),
        ("A--B", "A\u2013B"),
    ],
)
def test_accent_commands_become_the_characters_they_stand_for(written: str, meant: str) -> None:
    assert unescape(written) == meant
