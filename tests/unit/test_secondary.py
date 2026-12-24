"""Reading the helices and strands an mmCIF file states, and what to do when it states none."""

from pathlib import Path

import numpy as np

from nexus.datasets.secondary import code_string, stated_secondary
from nexus.datasets.structures import load_structures
from nexus.datasets.synthetic_structures import SyntheticStructureConfig, generate_structures

_ATOMS = """#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.auth_asym_id
ATOM 1 C CA ALA A 1 0.000 0.000 0.000 1 A
#
"""


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "entry.cif"
    path.write_text("data_TEST\n#\n_entry.id TEST\n" + body + _ATOMS, encoding="utf-8")
    return path


def test_helices_and_strands_are_read_from_the_records_that_state_them(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """#
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_auth_asym_id
_struct_conf.beg_auth_seq_id
_struct_conf.end_auth_asym_id
_struct_conf.end_auth_seq_id
HELX_RH_AL_P HELX1 A 3 A 6
TURN_P TURN1 A 7 A 8
#
loop_
_struct_sheet_range.sheet_id
_struct_sheet_range.id
_struct_sheet_range.beg_auth_asym_id
_struct_sheet_range.beg_auth_seq_id
_struct_sheet_range.end_auth_asym_id
_struct_sheet_range.end_auth_seq_id
A 1 A 9 A 10
""",
    )
    stated = stated_secondary(path)
    assert stated is not None
    # Residues 1 to 11: the helix at 3 to 6, the turn at 7 and 8, the strand at 9 and 10.
    assert code_string(range(1, 12), stated["A"]) == "--HHHH--EE-"
    assert code_string([7, 8], stated["A"]) == "--", "a turn is neither a helix nor a strand"


def test_a_file_that_states_nothing_says_so(tmp_path: Path) -> None:
    assert stated_secondary(_write(tmp_path, "")) is None


def test_the_label_numbering_is_used_when_the_author_numbering_is_absent(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """#
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_label_asym_id
_struct_conf.beg_label_seq_id
_struct_conf.end_label_asym_id
_struct_conf.end_label_seq_id
HELX_P HELX1 B 2 B 4
""",
    )
    stated = stated_secondary(path)
    assert stated is not None
    assert code_string(range(1, 6), stated["B"]) == "-HHH-"


def test_a_range_without_numbering_is_left_out(tmp_path: Path) -> None:
    """An entry may withhold a range. Guessing where it falls would be inventing it."""
    path = _write(
        tmp_path,
        """#
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_auth_asym_id
_struct_conf.beg_auth_seq_id
_struct_conf.end_auth_asym_id
_struct_conf.end_auth_seq_id
HELX_P HELX1 A ? A ?
HELX_P HELX2 A 5 A 7
""",
    )
    stated = stated_secondary(path)
    assert stated is not None
    assert code_string(range(1, 9), stated["A"]) == "----HHH-"


def test_a_residue_claimed_twice_keeps_the_first_claim(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """#
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_auth_asym_id
_struct_conf.beg_auth_seq_id
_struct_conf.end_auth_asym_id
_struct_conf.end_auth_seq_id
HELX_P HELX1 A 1 A 4
#
loop_
_struct_sheet_range.sheet_id
_struct_sheet_range.id
_struct_sheet_range.beg_auth_asym_id
_struct_sheet_range.beg_auth_seq_id
_struct_sheet_range.end_auth_asym_id
_struct_sheet_range.end_auth_seq_id
A 1 A 3 A 6
""",
    )
    stated = stated_secondary(path)
    assert stated is not None
    assert code_string(range(1, 7), stated["A"]) == "HHHHEE"


def test_a_generated_chain_carries_the_elements_it_was_built_from(tmp_path: Path) -> None:
    """The generator knows which segments are helices; the file must say the same."""
    data = generate_structures(
        SyntheticStructureConfig(families=1, members=1, segments=4, segment_length=12, seed=3)
    )
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    assert chains[0].secondary == "H" * 12 + "E" * 12 + "H" * 24
    assert len(chains[0].secondary or "") == len(chains[0])


def test_a_generated_chain_can_state_nothing(tmp_path: Path) -> None:
    data = generate_structures(
        SyntheticStructureConfig(families=1, members=1, state_secondary=False)
    )
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    assert chains[0].secondary is None
    assert np.all(np.isfinite(chains[0].coordinates)), "the coordinates are unaffected"
