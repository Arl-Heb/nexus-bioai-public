"""Descriptors, drug-likeness rules, scaffolds and similarity."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from nexus.chem import (
    ALERT_CATALOGUES,
    MORGAN_BITS,
    MORGAN_RADIUS,
    aromatic_rings,
    average_mass,
    bulk_tanimoto,
    drug_likeness,
    fingerprint,
    fraction_sp3,
    hydrogen_bond_acceptors,
    hydrogen_bond_donors,
    log_p,
    murcko_scaffold,
    polar_surface_area,
    rings,
    rotatable_bonds,
    structural_alerts,
)
from nexus.datasets.compounds import Compound
from nexus.engines.compounds.schemas import (
    CompoundDescriptors,
    ScaffoldGroup,
    SimilarPair,
    StructuralAlert,
)

# Lipinski's rule of five, as published: no more than one violation is the usual reading.
_LIPINSKI_MASS = 500.0
_LIPINSKI_LOG_P = 5.0
_LIPINSKI_DONORS = 5
_LIPINSKI_ACCEPTORS = 10
# Veber's rules for oral bioavailability.
_VEBER_ROTATABLE = 10
_VEBER_SURFACE = 140.0

FINGERPRINT = f"Morgan, radius {MORGAN_RADIUS}, {MORGAN_BITS} bits"


def lipinski_violations(mass: float, partition: float, donors: int, acceptors: int) -> int:
    return int(
        (mass > _LIPINSKI_MASS)
        + (partition > _LIPINSKI_LOG_P)
        + (donors > _LIPINSKI_DONORS)
        + (acceptors > _LIPINSKI_ACCEPTORS)
    )


def passes_veber(rotatable: int, surface: float) -> bool:
    return rotatable <= _VEBER_ROTATABLE and surface <= _VEBER_SURFACE


def describe(
    compound: Compound, catalogues: Sequence[str] = ALERT_CATALOGUES
) -> CompoundDescriptors:
    """All computed from the structure, none of it measured."""
    molecule = compound.molecule
    mass = average_mass(molecule)
    partition = log_p(molecule)
    donors = hydrogen_bond_donors(molecule)
    acceptors = hydrogen_bond_acceptors(molecule)
    rotatable = rotatable_bonds(molecule)
    surface = polar_surface_area(molecule)
    return CompoundDescriptors(
        compound_id=compound.identifier,
        canonical_smiles=compound.canonical_smiles,
        molecular_weight=mass,
        log_p=partition,
        polar_surface_area=surface,
        hydrogen_bond_donors=donors,
        hydrogen_bond_acceptors=acceptors,
        rotatable_bonds=rotatable,
        rings=rings(molecule),
        aromatic_rings=aromatic_rings(molecule),
        fraction_sp3=fraction_sp3(molecule),
        drug_likeness=drug_likeness(molecule),
        lipinski_violations=lipinski_violations(mass, partition, donors, acceptors),
        passes_veber=passes_veber(rotatable, surface),
        alerts=[
            StructuralAlert(catalogue=catalogue, name=name)
            for catalogue, name in structural_alerts(molecule, catalogues)
        ],
    )


def scaffolds(compounds: Sequence[Compound]) -> list[ScaffoldGroup]:
    groups: dict[str, list[str]] = {}
    for compound in compounds:
        groups.setdefault(murcko_scaffold(compound.molecule), []).append(compound.identifier)
    return [
        ScaffoldGroup(scaffold=scaffold, compound_count=len(members), members=sorted(members))
        for scaffold, members in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


def distance_matrix(compounds: Sequence[Compound]) -> NDArray[np.float64]:
    """1 - Tanimoto for every pair."""
    prints = [fingerprint(compound.molecule) for compound in compounds]
    size = len(compounds)
    matrix = np.zeros((size, size), dtype=float)
    for index in range(size - 1):
        rest = prints[index + 1 :]
        similarity = np.asarray(bulk_tanimoto(prints[index], rest), dtype=float)
        matrix[index, index + 1 :] = 1.0 - similarity
        matrix[index + 1 :, index] = 1.0 - similarity
    return matrix


def neighbours(compounds: Sequence[Compound], threshold: float) -> tuple[list[SimilarPair], int]:
    """Every pair above the threshold, most similar first."""
    prints = [fingerprint(compound.molecule) for compound in compounds]
    shapes = [murcko_scaffold(compound.molecule) for compound in compounds]
    pairs = []
    compared = 0
    for index, compound in enumerate(compounds[:-1]):
        rest = prints[index + 1 :]
        similarity = np.asarray(bulk_tanimoto(prints[index], rest), dtype=float)
        compared += len(rest)
        for offset in np.flatnonzero(similarity >= threshold):
            other = index + 1 + int(offset)
            pairs.append(
                SimilarPair(
                    first=compound.identifier,
                    second=compounds[other].identifier,
                    tanimoto=float(similarity[offset]),
                    same_scaffold=shapes[index] == shapes[other],
                )
            )
    return sorted(pairs, key=lambda pair: (-pair.tanimoto, pair.first, pair.second)), compared
