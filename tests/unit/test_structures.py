"""mmCIF validation: what is accepted, what is refused and what is only warned about."""

from pathlib import Path

import pytest

from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.structures import StructureCheck, check_structures
from nexus.datasets.synthetic_structures import (
    _COLUMNS,
    SyntheticStructureConfig,
    generate_structures,
)

ATOM_COLUMNS = "loop_\n" + "".join(f"_atom_site.{column}\n" for column in _COLUMNS)


def document(rows: list[str], name: str = "T") -> str:
    return f"data_{name}\n#\n{ATOM_COLUMNS}" + "\n".join(rows) + "\n#\n"


def atom(
    index: int,
    *,
    residue: str = "ALA",
    chain: str = "A",
    atom_name: str = "CA",
    group: str = "ATOM",
    model: int = 1,
) -> str:
    return (
        f"{group} {index} C {atom_name} . {residue} {chain} 1 {index} ? "
        f"{index * 3.8:.3f} 0.000 0.000 1.00 20.00 ? {index} {residue} {chain} {atom_name} {model}"
    )


def check(tmp_path: Path, files: dict[str, str], **changes: object) -> StructureCheck:
    data = generate_structures(SyntheticStructureConfig(families=1, members=1))
    manifest = data.manifest.model_dump(mode="json")
    manifest["study"]["sample_count"] = changes.get("sample_count")
    manifest["files"] = [{"name": name, "role": "structure_model"} for name in files]
    paths = {}
    for number, (name, text) in enumerate(files.items()):
        path = tmp_path / f"file{number}"
        path.write_text(text, encoding="utf-8")
        paths[name] = path
    return check_structures(DatasetManifest.model_validate(manifest), paths)


def codes(result: StructureCheck) -> set[str]:
    return {issue.code for issue in result.issues}


def test_a_simple_chain_is_parsed(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.cif": document([atom(i) for i in range(1, 31)])})
    assert result.issues == []
    assert result.data is not None
    chain = result.data[0]
    assert (chain.chain, len(chain)) == ("A", 30)
    assert chain.sequence == "A" * 30
    assert chain.coordinates.shape == (30, 3)
    assert result.summary is not None
    assert result.summary.residue_count == 30


def test_water_ligands_and_other_atoms_are_left_out(tmp_path: Path) -> None:
    rows = [atom(i) for i in range(1, 31)]
    rows += [atom(31, residue="HOH", group="HETATM"), atom(32, atom_name="CB")]
    result = check(tmp_path, {"a.cif": document(rows)})
    assert result.data is not None
    assert len(result.data[0]) == 30


def test_several_files_make_one_dataset(tmp_path: Path) -> None:
    rows = [atom(i) for i in range(1, 31)]
    result = check(
        tmp_path,
        {"a.cif": document(rows, name="A"), "b.cif": document(rows, name="B")},
        sample_count=2,
    )
    assert result.data is not None
    # A chain is named after its file, so two copies of one entry stay distinguishable.
    assert [chain.name for chain in result.data] == ["a:A", "b:A"]


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({"a.pdb": document([atom(i) for i in range(1, 31)])}, "unsupported_format"),
        ({"a.cif": "data_T\n#\nnot an mmCIF file at all\n"}, "unreadable_structure"),
        ({"a.cif": "data_T\n#\n"}, "unreadable_structure"),
        ({"a.cif": document([atom(i) for i in range(1, 6)])}, "no_usable_chain"),
        ({"a.cif": document([atom(1, residue="HOH", group="HETATM")])}, "no_protein_chain"),
    ],
)
def test_defects_are_errors(tmp_path: Path, files: dict[str, str], code: str) -> None:
    result = check(tmp_path, files)
    assert code in codes(result)
    assert result.data is None


def test_a_wrong_structure_count_is_an_error(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.cif": document([atom(i) for i in range(1, 31)])}, sample_count=7)
    assert "sample_count" in codes(result)


def test_two_models_use_the_first_and_warn(tmp_path: Path) -> None:
    rows = [atom(i) for i in range(1, 31)] + [atom(i, model=2) for i in range(1, 31)]
    result = check(tmp_path, {"a.cif": document(rows)})
    assert codes(result) == {"several_models"}
    assert result.data is not None
    assert len(result.data) == 1


def test_missing_residues_are_a_warning(tmp_path: Path) -> None:
    rows = [atom(i) for i in list(range(1, 21)) + list(range(41, 61))]
    result = check(tmp_path, {"a.cif": document(rows)})
    assert "unresolved_residues" in codes(result)
    assert result.data is not None


def test_a_generated_dataset_validates(tmp_path: Path) -> None:
    data = generate_structures(SyntheticStructureConfig(families=2, members=2))
    data.write(tmp_path)
    result = check_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    assert result.issues == []
    assert result.summary is not None
    assert result.summary.structure_count == 4
    assert result.summary.chain_count == 4
