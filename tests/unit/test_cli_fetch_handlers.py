"""What the fetch commands print, with the network standing in for itself.

These handlers can only run where a connector's host is reachable, so nothing exercised them and a
renamed attribute on a fetch result would have shown up as a crash in front of whoever ran the
command. The fetch itself is covered by the connector tests; what is checked here is the handler.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from apps import cli
from nexus.core.config import Settings

SETTINGS = Settings()


def _manifest(terms: str) -> SimpleNamespace:
    """Only the licence line is read out of it."""
    return SimpleNamespace(access=SimpleNamespace(license_or_terms=terms))


class _Written:
    """Every fetch result writes itself; the handlers only need to see that it happened."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)
        self.written_to: Path | None = None

    def write(self, where: Path) -> None:
        self.written_to = where


def test_the_pubmed_command_says_what_was_left_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        table=pd.DataFrame({"pmid": ["1", "2"]}),
        total_found=9,
        skipped=3,
        notices=["the term was broadened"],
        manifest=_manifest("public"),
    )
    monkeypatch.setattr(cli, "fetch", lambda _: result)
    cli._fetch_pubmed(
        SETTINGS,
        argparse.Namespace(
            dataset_id="fetched-0001", term="cancer", max_records=10, output=tmp_path / "out"
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 2 of 9 matching records" in printed
    assert "Left out 3" in printed
    assert "PubMed said of the query: the term was broadened" in printed
    assert result.written_to == tmp_path / "out"


def test_the_chembl_command_names_the_licence(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        table=pd.DataFrame({"compound": ["a"]}),
        measurements=12,
        total_found=30,
        notices=["only IC50 measurements were kept"],
        manifest=_manifest("CC BY-SA 3.0"),
    )
    monkeypatch.setattr(cli, "fetch_activities", lambda _: result)
    cli._fetch_chembl(
        SETTINGS,
        argparse.Namespace(
            dataset_id="fetched-0001",
            target="CHEMBL203",
            standard_type="IC50",
            assay_type="any",
            max_records=50,
            output=tmp_path / "out",
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 1 compounds from 12 of 30 measurements" in printed
    assert "Only IC50 measurements were kept" in printed
    assert "Licence: CC BY-SA 3.0" in printed


def test_the_geo_command_counts_the_annotated_features(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        matrix="feature,s1,s2\nA,1,2\nB,3,4\n",
        samples=["s1", "s2"],
        sample_columns=["title", "condition"],
        annotation=[("A", "TP53", "7157"), ("B", "", "")],
        manifest=_manifest("study's own terms"),
    )
    monkeypatch.setattr(cli, "fetch_series", lambda _: result)
    cli._fetch_geo(
        SETTINGS,
        argparse.Namespace(
            dataset_id="fetched-0001",
            series="GSE1",
            value_scale="log2",
            platform=None,
            subject_column=None,
            gene_symbols=True,
            output=tmp_path / "out",
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 2 samples by 2 features" in printed
    assert "Gene symbols: 1 of 2 features are annotated" in printed
    assert "Entrez gene ids: 1 of 2 features carry one" in printed
    assert "Read this study's own terms" in printed


def test_the_mgnify_command_says_what_was_not_bacterial(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        table=pd.DataFrame({"run1": [1, 2, 3], "run2": [4, 5, 6]}),
        other_reads={"Eukaryota": 40, "Viruses": 2},
        sample_columns=["biome"],
        manifest=_manifest("CC0"),
    )
    monkeypatch.setattr(cli, "fetch_study", lambda _: result)
    cli._fetch_mgnify(
        SETTINGS,
        argparse.Namespace(
            dataset_id="fetched-0001", study="MGYS00001188", output=tmp_path / "out"
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 2 runs by 3 taxa" in printed
    assert "Left out 42 reads" in printed


def test_the_pdb_command_describes_each_entry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        documents={"1abc.cif": "data_1ABC"},
        entries=[
            {
                "entry_id": "1ABC",
                "title": "Haemoglobin",
                "method": "X-RAY DIFFRACTION",
                "organism": "Homo sapiens",
                "resolution": 1.8,
            },
            {
                "entry_id": "2DEF",
                "title": "",
                "method": "NMR",
                "organism": "",
                "resolution": None,
            },
        ],
        manifest=_manifest("CC0 1.0"),
    )
    monkeypatch.setattr(cli, "fetch_structures", lambda _: result)
    cli._fetch_pdb(
        SETTINGS,
        argparse.Namespace(
            dataset_id="fetched-0001", entries=["1ABC", "2DEF"], name="Two", output=tmp_path / "out"
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 1 entries" in printed
    assert "1ABC: Haemoglobin [x-ray diffraction, Homo sapiens, 1.8 angstrom]" in printed
    # Nothing is known about the second one but its method, so it carries that alone.
    assert "2DEF: no title [nmr]" in printed


def test_an_import_of_references_lists_what_it_could_not_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    result = _Written(
        table=pd.DataFrame({"pmid": ["1"]}),
        skipped=[SimpleNamespace(reason="no title") for _ in range(7)],
        manifest=_manifest("public"),
    )
    monkeypatch.setattr(cli, "import_references", lambda *_: result)
    monkeypatch.setattr(cli, "summarise", lambda skipped: [f"{len(skipped)} without a title"])
    cli._import_references(
        SETTINGS,
        argparse.Namespace(
            file=tmp_path / "refs.ris",
            dataset_id="fetched-0001",
            name="Refs",
            output=tmp_path / "out",
        ),
    )
    printed = capsys.readouterr().out
    assert "Wrote 1 records" in printed
    assert "Left out 7 entries" in printed
    assert "7 without a title" in printed
    assert "and 2 more" in printed
