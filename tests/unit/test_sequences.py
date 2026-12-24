from pathlib import Path

import pytest

from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.sequences import SequenceCheck, check_sequences
from nexus.datasets.synthetic_proteins import SyntheticProteinConfig, generate_proteins


def check(tmp_path: Path, content: str | bytes, **changes: object) -> SequenceCheck:
    document = generate_proteins(SyntheticProteinConfig()).manifest.model_dump(mode="json")
    document["study"]["sample_count"] = changes.get("sample_count")
    name = str(changes.get("name", "x.fasta"))
    document["files"][0]["name"] = name
    path = tmp_path / "data"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    manifest = DatasetManifest.model_validate(document)
    return check_sequences(manifest, {name: path})


def test_records_are_parsed_and_normalised(tmp_path: Path) -> None:
    result = check(tmp_path, ">p1 first protein\r\nmkt\r\nAYI*\r\n\r\n>p2\nMKTX\n")
    assert result.data is not None
    first, second = result.data
    assert (first.identifier, first.description) == ("p1", "first protein")
    assert first.residues == "MKTAYI"
    assert not second.is_standard
    assert [issue.code for issue in result.issues] == ["non_standard_residues"]
    assert result.summary is not None
    assert (result.summary.residue_count, result.summary.longest) == (10, 6)


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "empty_table"),
        ("MKT\n>p1\nMKT\n", "not_fasta"),
        (">p1\nMKT\n>p1\nMKV\n", "duplicate_identifiers"),
        (">\nMKT\n", "missing_identifiers"),
        (">p1\n>p2\nMKT\n", "empty_sequences"),
        (">p1\nMK-T\n", "invalid_residues"),
        (">p1\nMK*T\n", "invalid_residues"),
        (">p1\nMK1T\n", "invalid_residues"),
        (">p1\nACGTACGT\n", "nucleotides"),
        (b">p1\n\xff\xfe\n", "not_utf8"),
        (">p1\n" + "M" * 100_001, "too_long"),
    ],
)
def test_defects_are_errors(tmp_path: Path, content: str | bytes, code: str) -> None:
    result = check(tmp_path, content)
    assert code in {issue.code for issue in result.errors}
    assert result.data is None


def test_count_format_and_repeats(tmp_path: Path) -> None:
    content = ">p1\nMKT\n>p2\nMKT\n"
    codes = [
        {issue.code for issue in result.issues}
        for result in (
            check(tmp_path, content),
            check(tmp_path, content, sample_count=3),
            check(tmp_path, content, name="x.csv"),
        )
    ]
    assert codes[0] == {"identical_sequences"}
    assert "sample_count" in codes[1]
    assert codes[2] == {"unsupported_format"}


def test_a_run_is_told_what_the_reading_noticed(tmp_path: Path) -> None:
    """A warning the dataset check raised used to stop at the loader. A run gets it now."""
    from nexus.datasets.sequences import load_sequences

    document = generate_proteins(SyntheticProteinConfig()).manifest.model_dump(mode="json")
    document["study"]["sample_count"] = None
    document["files"][0]["name"] = "x.fasta"
    path = tmp_path / "data"
    path.write_bytes(b">p1\nMKTAYI\n>p2\nMKTX\n")
    manifest = DatasetManifest.model_validate(document)

    notices: list[str] = []
    sequences = load_sequences(manifest, {"x.fasta": path}, notices)
    assert len(sequences) == 2
    assert notices == ["Non-standard residues in: p2"]
    # A caller that wants the sequences alone is unchanged.
    assert len(load_sequences(manifest, {"x.fasta": path})) == 2
