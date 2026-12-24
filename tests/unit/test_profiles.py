"""Validation of a HMMER profile library, read from its headers alone."""

from datetime import date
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
from nexus.datasets.profiles import check_profiles, library_path, load_profiles

LIBRARY = """HMMER3/f [3.3.2 | Nov 2020]
NAME  kinase
ACC   PF00069.1
DESC  Protein kinase domain
LENG  260
ALPH  amino
HMM      A      C
//
HMMER3/f [3.3.2 | Nov 2020]
NAME  globin
LENG  140
ALPH  amino
HMM      A      C
//
"""


def manifest(name: str = "families.hmm") -> DatasetManifest:
    return DatasetManifest(
        dataset_id="library",
        name="A profile library",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="synthetic data"),
        biology=Biology(modality=Modality.PROFILE, organism="synthetic"),
        study=Study(design="synthetic"),
        files=[ManifestFile(name=name, role=FileRole.PROFILE_LIBRARY)],
    )


def write(tmp_path: Path, text: str, name: str = "families.hmm") -> dict[str, Path]:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return {name: path}


def test_a_library_is_summarised_by_its_headers(tmp_path: Path) -> None:
    paths = write(tmp_path, LIBRARY)
    check = check_profiles(manifest(), paths)
    assert not check.errors
    assert check.summary is not None
    assert check.summary.profile_count == 2
    assert check.summary.format_version == "HMMER3/f"
    assert check.summary.alphabet == "amino"
    assert check.summary.shortest == 140
    assert check.summary.longest == 260
    profiles = load_profiles(manifest(), paths)
    assert [item.name for item in profiles] == ["kinase", "globin"]
    assert profiles[0].accession == "PF00069.1"
    assert profiles[0].description == "Protein kinase domain"
    # The second profile states neither, and the first one's must not carry over.
    assert profiles[1].accession == ""
    assert profiles[1].description == ""
    assert library_path(manifest(), paths) == paths["families.hmm"]


def test_a_pressed_index_is_not_the_library(tmp_path: Path) -> None:
    """hmmpress writes .h3m and friends; the search presses the .hmm itself."""
    paths = write(tmp_path, LIBRARY, name="families.h3m")
    check = check_profiles(manifest("families.h3m"), paths)
    assert [issue.code for issue in check.errors] == ["unsupported_format"]


def test_a_file_that_is_not_a_library_is_refused(tmp_path: Path) -> None:
    paths = write(tmp_path, ">query\nMKAL\n")
    check = check_profiles(manifest(), paths)
    assert [issue.code for issue in check.errors] == ["not_a_profile_library"]
    assert "register the .hmm itself" in check.errors[0].message


def test_a_header_without_a_profile_is_refused(tmp_path: Path) -> None:
    paths = write(tmp_path, "HMMER3/f [3.3.2 | Nov 2020]\n")
    check = check_profiles(manifest(), paths)
    assert [issue.code for issue in check.errors] == ["empty_library"]


def test_two_profiles_of_one_name_are_refused(tmp_path: Path) -> None:
    paths = write(tmp_path, LIBRARY + LIBRARY)
    check = check_profiles(manifest(), paths)
    assert "duplicate_names" in {issue.code for issue in check.errors}
    assert "kinase" in check.errors[0].message


def test_a_nucleotide_library_is_refused(tmp_path: Path) -> None:
    """The search compares protein sequences, so a DNA library cannot be used with it."""
    paths = write(tmp_path, LIBRARY.replace("amino", "DNA"))
    check = check_profiles(manifest(), paths)
    assert [issue.code for issue in check.errors] == ["not_a_protein_library"]
    assert "DNA alphabet" in check.errors[0].message


def test_an_unreadable_length_is_reported(tmp_path: Path) -> None:
    paths = write(tmp_path, LIBRARY.replace("LENG  260", "LENG  long"))
    check = check_profiles(manifest(), paths)
    assert "unreadable_length" in {issue.code for issue in check.errors}


def test_loading_an_unusable_library_raises(tmp_path: Path) -> None:
    paths = write(tmp_path, ">query\nMKAL\n")
    with pytest.raises(InvalidInputError, match="cannot be used"):
        load_profiles(manifest(), paths)
