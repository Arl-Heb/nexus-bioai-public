"""Compounds to feature matrix, and scaffold groups."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from nexus import chem
from nexus.datasets.compounds import Compound

DESCRIPTORS = (
    "molecular_weight",
    "log_p",
    "polar_surface_area",
    "hydrogen_bond_donors",
    "hydrogen_bond_acceptors",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
    "fraction_sp3",
)
_DESCRIBE = {
    "molecular_weight": chem.average_mass,
    "log_p": chem.log_p,
    "polar_surface_area": chem.polar_surface_area,
    "hydrogen_bond_donors": chem.hydrogen_bond_donors,
    "hydrogen_bond_acceptors": chem.hydrogen_bond_acceptors,
    "rotatable_bonds": chem.rotatable_bonds,
    "rings": chem.rings,
    "aromatic_rings": chem.aromatic_rings,
    "fraction_sp3": chem.fraction_sp3,
}


def as_standardised(compounds: Sequence[Compound]) -> list[Compound]:
    """Standardise first, or salts and tautomers of one compound look like different compounds."""
    return [
        replace(item, molecule=item.standard.molecule, canonical_smiles=item.standard.smiles)
        for item in compounds
    ]


def descriptor_matrix(compounds: Sequence[Compound]) -> NDArray[np.float64]:
    return np.array(
        [[float(_DESCRIBE[name](item.molecule)) for name in DESCRIPTORS] for item in compounds],
        dtype=np.float64,
    )


def fingerprint_matrix(compounds: Sequence[Compound]) -> NDArray[np.float64]:
    """Dense 0/1 Morgan fingerprints, for scikit-learn."""
    rows = np.zeros((len(compounds), chem.MORGAN_BITS), dtype=np.float64)
    for index, item in enumerate(compounds):
        for bit in chem.fingerprint(item.molecule).GetOnBits():
            rows[index, bit] = 1.0
    return rows


def featurise(
    compounds: Sequence[Compound], *, fingerprints: bool, descriptors: bool
) -> tuple[NDArray[np.float64], list[str]]:
    blocks: list[NDArray[np.float64]] = []
    names: list[str] = []
    if fingerprints:
        blocks.append(fingerprint_matrix(compounds))
        names.extend(f"bit_{index}" for index in range(chem.MORGAN_BITS))
    if descriptors:
        blocks.append(descriptor_matrix(compounds))
        names.extend(DESCRIPTORS)
    if not blocks:
        raise ValueError("At least one of fingerprints or descriptors must be used")
    return np.hstack(blocks), names


def scaffold_groups(compounds: Sequence[Compound]) -> NDArray[np.str_]:
    """Bemis-Murcko scaffold per compound. A random split would leak whole series."""
    return np.array(
        [chem.murcko_scaffold(item.molecule) or item.canonical_smiles for item in compounds]
    )
