"""Synthetic alpha carbon traces with known folds. They match no real protein by design."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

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

_RESIDUES = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
_THREE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
    "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
    "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}  # fmt: skip
_BOND = 3.8
_HELIX_RADIUS, _HELIX_RISE, _HELIX_TURN = 2.3, 1.5, 100.0
_STRAND_RISE, _STRAND_SWING = 3.3, 0.9
Element = Literal["helix", "strand"]
_COLUMNS = [
    "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
    "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x",
    "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "pdbx_formal_charge", "auth_seq_id",
    "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num",
]  # fmt: skip


class SyntheticStructureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "synthetic-structures"
    seed: int = Field(default=1, ge=0, description="Fixes the fold of every family")
    cohort_seed: int = Field(
        default=1, ge=0, description="Fixes the members. One seed, two cohorts: relatives."
    )
    families: int = Field(default=3, ge=1, le=50)
    members: int = Field(default=2, ge=1, le=20)
    segments: int = Field(default=4, ge=2, le=20, description="Secondary structure elements")
    segment_length: int = Field(default=12, ge=5, le=100)
    displacement: float = Field(
        default=0.5, ge=0, le=5, description="Standard deviation of the coordinate noise, angstrom"
    )
    substitution_rate: float = Field(default=0.2, ge=0, le=1)
    state_secondary: bool = Field(
        default=True,
        description=(
            "Write the helix and strand records, as a deposited entry does. False leaves them "
            "out, as a predicted model does, and the fractions are then inferred from the trace."
        ),
    )


@dataclass(frozen=True)
class SyntheticStructures:
    manifest: DatasetManifest
    documents: dict[str, str]
    folds: dict[str, int]

    def write(self, directory: Path) -> None:
        """Write one mmCIF file per structure, the manifest and the true fold of each."""
        directory.mkdir(parents=True, exist_ok=True)
        for name, document in self.documents.items():
            (directory / name).write_text(document, encoding="utf-8", newline="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (directory / "known_truth.json").write_text(
            json.dumps(self.folds, indent=2) + "\n", encoding="utf-8"
        )


def _segment(kind: Element, length: int) -> NDArray[np.float64]:
    """A helix or a strand along z, starting at the origin."""
    steps = np.arange(length, dtype=float)
    if kind == "helix":
        angle = np.deg2rad(_HELIX_TURN) * steps
        trace = np.stack(
            [_HELIX_RADIUS * np.cos(angle), _HELIX_RADIUS * np.sin(angle), _HELIX_RISE * steps],
            axis=1,
        )
    else:
        trace = np.stack(
            [_STRAND_SWING * (-1.0) ** steps, np.zeros(length), _STRAND_RISE * steps], axis=1
        )
    return np.asarray(trace - trace[0], dtype=float)


def _rotation(generator: np.random.Generator) -> NDArray[np.float64]:
    """A uniformly distributed rotation, from the QR decomposition of a Gaussian matrix."""
    q, r = np.linalg.qr(generator.normal(size=(3, 3)))
    oriented = np.asarray(q * np.sign(np.diag(r)), dtype=float)
    if np.linalg.det(oriented) > 0:
        return oriented
    return np.asarray(-oriented, dtype=float)


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    length = float(np.linalg.norm(vector))
    return np.asarray(vector / length if length else [0.0, 0.0, 1.0], dtype=float)


def _fold(
    generator: np.random.Generator, config: SyntheticStructureConfig
) -> tuple[NDArray[np.float64], list[tuple[Element, int, int]]]:
    """Chain secondary structure elements together, each in its own random orientation."""
    trace = np.zeros((0, 3))
    end = np.zeros(3)
    elements: list[tuple[Element, int, int]] = []
    for index in range(config.segments):
        kind: Element = "helix" if generator.random() < 0.5 else "strand"
        rotation = _rotation(generator)
        if index:
            # Turn the element so that it points from the chain's end back to its centre.
            inward = _unit(trace.mean(axis=0) - end)
            rotation = np.asarray(_align_to(rotation[:, 2], inward) @ rotation, dtype=float)
        segment = _segment(kind, config.segment_length) @ rotation.T
        start = end + _BOND * _unit(trace.mean(axis=0) - end if index else generator.normal(size=3))
        placed = segment + start
        elements.append((kind, len(trace) + 1, len(trace) + len(placed)))
        trace = np.vstack([trace, placed])
        end = placed[-1]
    return trace, elements


def _align_to(source: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """The rotation taking one unit vector onto another, by Rodrigues' formula."""
    axis = np.cross(source, target)
    sine, cosine = float(np.linalg.norm(axis)), float(np.dot(source, target))
    if sine < 1e-12:
        return np.eye(3) if cosine > 0 else -np.eye(3)
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.asarray(np.eye(3) + skew + skew @ skew * (1 - cosine) / sine**2, dtype=float)


_CONF_COLUMNS = (
    "conf_type_id",
    "id",
    "beg_auth_asym_id",
    "beg_auth_seq_id",
    "end_auth_asym_id",
    "end_auth_seq_id",
)
_SHEET_COLUMNS = (
    "sheet_id",
    "id",
    "beg_auth_asym_id",
    "beg_auth_seq_id",
    "end_auth_asym_id",
    "end_auth_seq_id",
)


def _secondary_block(chain: str, elements: Sequence[tuple[Element, int, int]]) -> str:
    """The helix and strand records, in the categories a deposited entry uses for them."""
    helices = [item for item in elements if item[0] == "helix"]
    strands = [item for item in elements if item[0] == "strand"]
    blocks = []
    if helices:
        columns = "\n".join(f"_struct_conf.{column}" for column in _CONF_COLUMNS)
        rows = "\n".join(
            f"HELX_P HELX{index} {chain} {first} {chain} {last}"
            for index, (_, first, last) in enumerate(helices, start=1)
        )
        blocks.append(f"#\nloop_\n{columns}\n{rows}\n")
    if strands:
        columns = "\n".join(f"_struct_sheet_range.{column}" for column in _SHEET_COLUMNS)
        rows = "\n".join(
            f"A {index} {chain} {first} {chain} {last}"
            for index, (_, first, last) in enumerate(strands, start=1)
        )
        blocks.append(f"#\nloop_\n{columns}\n{rows}\n")
    return "".join(blocks)


def _document(
    name: str,
    chain: str,
    sequence: str,
    trace: NDArray[np.float64],
    elements: Sequence[tuple[Element, int, int]],
) -> str:
    rows = []
    for index, (letter, (x, y, z)) in enumerate(zip(sequence, trace, strict=True), start=1):
        residue = _THREE_LETTER[letter]
        rows.append(
            f"ATOM {index} C CA . {residue} {chain} 1 {index} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 ? {index} {residue} {chain} CA 1"
        )
    columns = "\n".join(f"_atom_site.{column}" for column in _COLUMNS)
    return (
        f"data_{name}\n#\n_entry.id {name}\n"
        "_struct.title 'Synthetic alpha carbon trace, not a real protein'\n"
        + _secondary_block(chain, elements)
        + f"#\nloop_\n{columns}\n"
        + "\n".join(rows)
        + "\n#\n"
    )


def generate_structures(config: SyntheticStructureConfig) -> SyntheticStructures:
    """Build one fold per family and perturb it into members. One configuration, one dataset."""
    folds = np.random.default_rng(config.seed)
    generator = np.random.default_rng([config.seed, config.cohort_seed])
    documents, truth, files = {}, {}, []
    for family in range(config.families):
        shape, elements = _fold(folds, config)
        ancestor = folds.choice(_RESIDUES, len(shape))
        for member in range(config.members):
            changed = generator.random(len(shape)) < config.substitution_rate
            letters = np.where(changed, generator.choice(_RESIDUES, len(shape)), ancestor)
            noise = generator.normal(0, config.displacement, shape.shape)
            placed = (shape + noise) @ _rotation(generator).T + generator.uniform(-30, 30, 3)
            name = f"SYNS{family:03d}{config.cohort_seed:02d}{member:03d}"
            truth[name] = family
            documents[f"{name}.cif"] = _document(
                name, "A", "".join(letters), placed, elements if config.state_secondary else ()
            )
            files.append(ManifestFile(name=f"{name}.cif", role=FileRole.STRUCTURE_MODEL))
    manifest = DatasetManifest(
        dataset_id=config.dataset_id,
        name="Synthetic structure families",
        description=(
            "Computer-generated alpha carbon traces that describe no real protein. "
            f"Generator settings: {config.model_dump_json()}"
        ),
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.STRUCTURE),
        study=Study(design="Simulated protein folds", sample_count=len(documents)),
        files=files,
    )
    return SyntheticStructures(manifest, documents, truth)
