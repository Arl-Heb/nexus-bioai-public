"""Read mmCIF structures. Only the first model's alpha carbons are kept."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBExceptions import PDBConstructionException, PDBConstructionWarning
from numpy.typing import NDArray
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import DatasetManifest, FileRole
from nexus.datasets.secondary import code_string, stated_secondary

_SUFFIXES = {".cif", ".mmcif"}
_MAX_FILE_BYTES = 50 * 1024 * 1024
_MAX_RESIDUES = 20_000
# Below this a chain is a peptide or a crystallisation tag, not a fold to compare.
MIN_CHAIN_RESIDUES = 20


class StructureSummary(BaseModel):
    kind: Literal["structures"] = "structures"
    structure_count: int
    chain_count: int
    residue_count: int
    shortest_chain: int
    longest_chain: int


@dataclass(frozen=True)
class StructureChain:
    structure: str
    chain: str
    sequence: str
    residue_numbers: tuple[int, ...]
    coordinates: NDArray[np.float64]
    secondary: str | None = None
    """One character per residue, H, E or -, when the file states where the helices and
    strands are. None when it states nothing, which is usual for a predicted model."""

    @property
    def name(self) -> str:
        return f"{self.structure}:{self.chain}"

    def __len__(self) -> int:
        return len(self.sequence)


StructureCheck = DatasetCheck[list[StructureChain], StructureSummary]


def _chains(name: str, path: Path, check: StructureCheck) -> list[StructureChain]:
    """Chains are named after the file, since entry ids aren't always unique."""
    parser = MMCIFParser(QUIET=True)
    with warnings.catch_warnings():
        # Discontinuous chains and unknown residues are reported as issues below.
        warnings.simplefilter("ignore", PDBConstructionWarning)
        try:
            structure = parser.get_structure(Path(name).stem, str(path))
        except (PDBConstructionException, ValueError, KeyError, IndexError) as error:
            check.error("unreadable_structure", f"{name}: {type(error).__name__}: {error}")
            return []
    try:
        stated = stated_secondary(path)
    except (ValueError, KeyError, IndexError) as error:
        check.warn(
            "unreadable_secondary",
            f"{name}: the secondary structure records could not be read "
            f"({type(error).__name__}), so it is inferred from the trace instead.",
        )
        stated = None
    models = list(structure)
    if not models:
        check.error("unreadable_structure", f"{name}: the file contains no coordinates")
        return []
    if len(models) > 1:
        check.warn(
            "several_models",
            f"{name} holds {len(models)} models, as an NMR entry does. Only the first is used.",
        )
    chains = []
    for chain in models[0]:
        residues, numbers, letters = [], [], []
        for residue in chain:
            # Water, ligands and ions are HETATM records with a flag in the id.
            if residue.id[0].strip() or "CA" not in residue:
                continue
            letter = protein_letters_3to1_extended.get(residue.get_resname().upper(), "X")
            letters.append(letter)
            numbers.append(int(residue.id[1]))
            residues.append(residue["CA"].get_coord())
        if residues:
            chains.append(
                StructureChain(
                    structure=structure.id,
                    chain=chain.id,
                    sequence="".join(letters),
                    residue_numbers=tuple(numbers),
                    coordinates=np.asarray(residues, dtype=float),
                    secondary=(
                        code_string(numbers, stated.get(chain.id, {}))
                        if stated is not None
                        else None
                    ),
                )
            )
    if not chains:
        check.error(
            "no_protein_chain",
            f"{name}: no chain with alpha carbons. Nucleic acids and ligands alone cannot be "
            "compared as folds.",
        )
    return chains


def _check_chains(chains: Sequence[StructureChain], check: StructureCheck) -> None:
    short = [chain.name for chain in chains if len(chain) < MIN_CHAIN_RESIDUES]
    unknown = [chain.name for chain in chains if chain.sequence.count("X") > len(chain) // 2]
    gaps = [
        chain.name
        for chain in chains
        if chain.residue_numbers[-1] - chain.residue_numbers[0] + 1 != len(chain)
    ]
    if short:
        check.warn(
            "short_chains",
            f"Shorter than {MIN_CHAIN_RESIDUES} residues, so not compared: {examples(short)}",
        )
    if unknown:
        check.warn("unknown_residues", f"Mostly unrecognised residue names in: {examples(unknown)}")
    if gaps:
        check.warn(
            "unresolved_residues",
            f"Residues are missing from the model, as unresolved loops are: {examples(gaps)}",
        )
    if all(len(chain) < MIN_CHAIN_RESIDUES for chain in chains):
        check.error(
            "no_usable_chain",
            f"Every chain is shorter than {MIN_CHAIN_RESIDUES} residues",
        )


def check_structures(manifest: DatasetManifest, paths: Mapping[str, Path]) -> StructureCheck:
    check = StructureCheck()
    chains: list[StructureChain] = []
    for file in manifest.files:
        if file.role is not FileRole.STRUCTURE_MODEL:
            continue
        name = file.name
        if Path(name).suffix.lower() not in _SUFFIXES:
            check.error("unsupported_format", f"{name}: use .cif or .mmcif")
            continue
        path = paths[name]
        if path.stat().st_size > _MAX_FILE_BYTES:
            check.error("too_large", f"{name}: larger than {_MAX_FILE_BYTES // 1024 // 1024} MiB")
            continue
        chains.extend(_chains(name, path, check))
    if not chains:
        if not check.errors:
            check.error("empty_dataset", "The dataset contains no protein chains")
        return check
    names = [chain.name for chain in chains]
    if len(set(names)) != len(names):
        check.error("duplicate_chains", "Two files use the same structure and chain identifier")
    residues = sum(len(chain) for chain in chains)
    if residues > _MAX_RESIDUES:
        check.error("too_many_residues", f"{residues} residues, above the limit of {_MAX_RESIDUES}")
        return check
    _check_chains(chains, check)
    declared = manifest.study.sample_count
    structures = len({chain.structure for chain in chains})
    if declared is not None and declared != structures:
        check.error("sample_count", f"Manifest declares {declared} structures, found {structures}")
    lengths = [len(chain) for chain in chains]
    check.summary = StructureSummary(
        structure_count=structures,
        chain_count=len(chains),
        residue_count=residues,
        shortest_chain=min(lengths),
        longest_chain=max(lengths),
    )
    if not check.errors:
        check.data = chains
    return check


def load_structures(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[StructureChain]:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_structures(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "The dataset failed validation", [issue.model_dump() for issue in check.errors]
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data
