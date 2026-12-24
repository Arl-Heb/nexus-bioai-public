"""Compound table validation: what is accepted, refused and only warned about."""

from pathlib import Path

import pytest

from nexus.chem import parse, write_sdf
from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import CompoundCheck, check_compounds, load_compounds
from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.synthetic_compounds import SyntheticCompoundConfig, generate_compounds

HEADER = "compound_id,smiles\n"


def check(tmp_path: Path, content: str | bytes, **changes: object) -> CompoundCheck:
    document = generate_compounds(SyntheticCompoundConfig()).manifest.model_dump(mode="json")
    document["study"]["sample_count"] = changes.get("sample_count")
    name = str(changes.get("name", "x.csv"))
    document["files"][0]["name"] = name
    path = tmp_path / "data"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return check_compounds(DatasetManifest.model_validate(document), {name: path})


def test_rows_are_parsed_and_canonicalised(tmp_path: Path) -> None:
    result = check(
        tmp_path, "compound_id,smiles,activity\nC1,OC(=O)C,5.2\nC2,c1ccccc1,4.0\n", name="x.csv"
    )
    assert result.data is not None
    first, second = result.data
    # The same molecule written either way canonicalises to one string.
    assert first.canonical_smiles == "CC(=O)O"
    assert first.properties == {"activity": "5.2"}
    assert second.canonical_smiles == "c1ccccc1"
    assert result.summary is not None
    assert (result.summary.compound_count, result.summary.distinct_structures) == (2, 2)
    assert result.summary.property_columns == ["activity"]


def test_a_tab_separated_file_is_read_as_one(tmp_path: Path) -> None:
    result = check(tmp_path, "compound_id\tsmiles\nC1\tCCO\n", name="x.tsv")
    assert result.data is not None
    assert result.data[0].canonical_smiles == "CCO"


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "unreadable_table"),
        (HEADER, "empty_table"),
        ("id,smiles\nC1,CCO\n", "missing_column"),
        ("compound_id,structure\nC1,CCO\n", "missing_column"),
        (HEADER + "C1,C(C)(C)(C)(C)C\n", "invalid_smiles"),
        (HEADER + "C1,\n", "invalid_smiles"),
        (HEADER + "C1,CCO\nC1,CCC\n", "duplicate_identifiers"),
        (HEADER + ",CCO\n", "missing_identifiers"),
        (HEADER + "C1," + "C" * 201 + "\n", "not_a_small_molecule"),
        (b"compound_id,smiles\nC1,\xff\xfe\n", "not_utf8"),
    ],
)
def test_defects_are_errors(tmp_path: Path, content: str | bytes, code: str) -> None:
    result = check(tmp_path, content)
    assert code in {issue.code for issue in result.errors}
    assert result.data is None


def test_a_format_that_is_not_a_compound_set_is_refused(tmp_path: Path) -> None:
    result = check(tmp_path, HEADER + "C1,CCO\n", name="x.xlsx")
    assert [issue.code for issue in result.errors] == ["unsupported_format"]


def sdf_of(records: list[tuple[str, str, dict[str, str]]], *, in_space: bool = False) -> str:
    """Write records as an SDF the way a real file is written, through RDKit itself."""
    molecules = []
    for title, smiles, tags in records:
        molecule = parse(smiles)
        assert molecule is not None, smiles
        molecules.append((title, molecule, tags))
    return write_sdf(molecules, in_space=in_space)


def test_an_sdf_file_is_read_with_its_tags(tmp_path: Path) -> None:
    content = sdf_of(
        [
            ("A1", "OC(=O)C", {"activity": "5.2", "source": "made here"}),
            ("A2", "c1ccccc1", {"activity": "4.0"}),
        ]
    )
    result = check(tmp_path, content, name="x.sdf")
    assert result.data is not None
    first, second = result.data
    # The identifier comes from the title line, and the structure from the connection table.
    assert (first.identifier, first.canonical_smiles) == ("A1", "CC(=O)O")
    assert (second.identifier, second.canonical_smiles) == ("A2", "c1ccccc1")
    # Every tag of the file becomes a property, and a record missing one gets an empty value.
    assert first.properties == {"activity": "5.2", "source": "made here"}
    assert second.properties == {"activity": "4.0", "source": ""}
    assert result.summary is not None
    assert result.summary.property_columns == ["activity", "source"]
    assert "coordinates_dropped" not in {issue.code for issue in result.issues}


def test_a_compound_id_tag_beats_the_title_line(tmp_path: Path) -> None:
    content = sdf_of([("written in the title", "CCO", {"Compound_ID": "C7", "activity": "1.0"})])
    result = check(tmp_path, content, name="x.sdf")
    assert result.data is not None
    assert result.data[0].identifier == "C7"
    # The identifier tag is not also carried as a property.
    assert result.data[0].properties == {"activity": "1.0"}


def test_coordinates_are_dropped_and_the_stereochemistry_is_not(tmp_path: Path) -> None:
    """A 3D record keeps which enantiomer it is, which is the part anything downstream uses."""
    content = sdf_of([("A1", "C[C@H](N)C(=O)O", {}), ("A2", "C[C@@H](N)C(=O)O", {})], in_space=True)
    result = check(tmp_path, content, name="x.sdf")
    assert result.data is not None
    first, second = result.data
    assert first.canonical_smiles != second.canonical_smiles
    assert "@" in first.canonical_smiles
    assert "coordinates_dropped" in {issue.code for issue in result.issues}


def test_an_sdf_record_without_a_name_is_refused(tmp_path: Path) -> None:
    result = check(tmp_path, sdf_of([("A1", "CCO", {}), ("", "CCC", {})]), name="x.sdf")
    assert [issue.code for issue in result.errors] == ["missing_identifiers"]
    assert "1 of 2 records" in result.errors[0].message


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "empty_table"),
        ("\n\n\n  0  0\n$$$$\n", "invalid_structure"),
    ],
)
def test_sdf_defects_are_errors(tmp_path: Path, content: str, code: str) -> None:
    result = check(tmp_path, content, name="x.sdf")
    assert code in {issue.code for issue in result.errors}
    assert result.data is None


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (HEADER + "C1,CCO\nC2,OCC\n", "duplicate_structures"),
        (HEADER + "C1,[Na+].[Cl-]\n", "mixtures"),
        (HEADER + "C1,CC(=O)[O-]\n", "charged"),
        # Aspirin and its sodium salt: the same compound written two ways.
        (
            HEADER + "C1,CC(=O)Oc1ccccc1C(=O)O\nC2,CC(=O)Oc1ccccc1C(=O)[O-].[Na+]\n",
            "duplicate_after_standardisation",
        ),
        # Cyclohexanone and its enol.
        (HEADER + "C1,O=C1CCCCC1\nC2,OC1=CCCCC1\n", "duplicate_after_standardisation"),
    ],
)
def test_suspicious_rows_are_warnings(tmp_path: Path, content: str, code: str) -> None:
    result = check(tmp_path, content)
    assert code in {issue.code for issue in result.issues}
    assert not result.errors
    assert result.data is not None


def test_identical_structures_are_not_reported_twice(tmp_path: Path) -> None:
    """Two rows with the same structure are one warning, not also a standardisation warning."""
    result = check(tmp_path, HEADER + "C1,CCO\nC2,OCC\n")
    codes = [issue.code for issue in result.issues]
    assert "duplicate_structures" in codes
    assert "duplicate_after_standardisation" not in codes


def test_the_summary_counts_structures_after_standardisation(tmp_path: Path) -> None:
    result = check(
        tmp_path,
        HEADER + "C1,CC(=O)Oc1ccccc1C(=O)O\nC2,CC(=O)Oc1ccccc1C(=O)[O-].[Na+]\nC3,CCO\n",
    )
    assert result.summary is not None
    assert result.summary.distinct_structures == 3
    assert result.summary.distinct_skeletons == 2


def test_a_declared_count_must_match(tmp_path: Path) -> None:
    result = check(tmp_path, HEADER + "C1,CCO\n", sample_count=2)
    assert [issue.code for issue in result.errors] == ["sample_count"]


def test_loading_a_broken_table_raises(tmp_path: Path) -> None:
    document = generate_compounds(SyntheticCompoundConfig()).manifest.model_dump(mode="json")
    document["study"]["sample_count"] = None
    document["files"][0]["name"] = "x.csv"
    path = tmp_path / "data"
    path.write_text(HEADER + "C1,notasmiles(\n", encoding="utf-8")
    manifest = DatasetManifest.model_validate(document)
    with pytest.raises(InvalidInputError):
        load_compounds(manifest, {"x.csv": path})


def test_a_gzipped_file_is_read_like_the_file_it_holds(tmp_path: Path) -> None:
    """PubChem and ChEMBL ship compressed, and the compression says nothing about the content."""
    import gzip

    records = [("A1", "OC(=O)C", {"activity": "5.2"}), ("A2", "c1ccccc1", {"activity": "4.0"})]
    packed = check(tmp_path, gzip.compress(sdf_of(records).encode()), name="x.sdf.gz")
    assert not packed.errors
    assert packed.data is not None
    assert [item.identifier for item in packed.data] == ["A1", "A2"]
    assert packed.data[0].canonical_smiles == "CC(=O)O"
    assert packed.data[0].properties == {"activity": "5.2"}
    # A table is read the same way, because pandas decompresses by the name it is given.
    table = check(tmp_path, gzip.compress((HEADER + "C1,CCO\n").encode()), name="x.csv.gz")
    assert not table.errors
    assert table.data is not None
    assert table.data[0].canonical_smiles == "CCO"
    # The defect in a compressed file is reported as the defect, not as a broken file.
    empty = check(tmp_path, gzip.compress(HEADER.encode()), name="x.csv.gz")
    assert [issue.code for issue in empty.errors] == ["empty_table"]
    # And what is still not a compound set stays refused, compressed or not.
    wrong = check(tmp_path, gzip.compress(b"x"), name="x.xlsx.gz")
    assert [issue.code for issue in wrong.errors] == ["unsupported_format"]
