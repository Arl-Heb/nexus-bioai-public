"""Synthetic alpha carbon traces with known folds. They match no real protein by design."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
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
# Two strands of a sheet sit about this far apart, measured between the alpha carbons that face
# each other. Two residues bridge the gap between them, each a bond from the last.
_SHEET_SPACING, _TURN = 4.8, 2
Element = Literal["helix", "strand"]
_COLUMNS = [
    "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
    "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x",
    "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "pdbx_formal_charge", "auth_seq_id",
    "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num",
]  # fmt: skip


class SyntheticStructureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = Field(
        default="synthetic-structures", description="Name the dataset is written under"
    )
    seed: int = Field(default=1, ge=0, description="Fixes the fold of every family")
    cohort_seed: int = Field(
        default=1, ge=0, description="Fixes the members. One seed, two cohorts: relatives."
    )
    families: int = Field(default=3, ge=1, le=50, description="Folds to generate")
    members: int = Field(default=2, ge=1, le=20, description="Structures per fold")
    segments: int = Field(default=4, ge=2, le=20, description="Secondary structure elements")
    segment_length: int = Field(default=12, ge=5, le=100, description="Residues in each element")
    displacement: float = Field(
        default=0.5, ge=0, le=5, description="Standard deviation of the coordinate noise, angstrom"
    )
    hairpins: int = Field(
        default=0,
        ge=0,
        le=10,
        description=(
            "Segments built as a pair of strands side by side, the way a sheet is held "
            "together, instead of one element pointing where the fold takes it. Each counts "
            "as one of `segments`."
        ),
    )
    split_members: int = Field(
        default=0,
        ge=0,
        description=(
            "Extra members per family written as two chains instead of one, cut between two "
            "elements. The shape is untouched, so a sheet straddling the cut is a sheet held "
            "between two chains, which is what most deposited sheets are."
        ),
    )
    permutation_linker: int = Field(
        default=0,
        ge=0,
        le=50,
        description="Residues joining the old termini of a permuted member, belonging to neither "
        "half of the fold. 0 rearranges the parent's residues and adds nothing, which is the easy "
        "end: a real permutant carries a linker",
    )
    permuted_members: int = Field(
        default=0,
        ge=0,
        le=10,
        description=(
            "Extra members per family whose chain is cut between two elements and joined the "
            "other way round, which is what a circular permutation is. The shape is the same; "
            "only the order the chain visits it in differs."
        ),
    )
    vary_shapes: bool = Field(
        default=False,
        description=(
            "Draw each family's own number of elements, element length and packing, so two "
            "families are unrelated folds rather than two arrangements of the same parts. Off by "
            "default, because every measurement recorded against this generator was made with "
            "families built to one plan"
        ),
    )
    substitution_rate: float = Field(
        default=0.2, ge=0, le=1, description="Share of a member's residues changed from the fold's"
    )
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
    permutation_cuts: dict[str, int] = field(default_factory=dict)
    """Where the chain was joined, by residue number, for each permuted member."""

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
        if self.permutation_cuts:
            (directory / "known_permutations.json").write_text(
                json.dumps(self.permutation_cuts, indent=2) + "\n", encoding="utf-8"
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


def _hairpin(length: int) -> NDArray[np.float64]:
    """Two strands running against each other at a sheet's spacing, joined by a turn.

    Their pleats are out of phase by one residue, so the alpha carbons that face each other
    across the sheet are the ones a pairing rule should find.
    """
    first = _segment("strand", length)
    back = _segment("strand", length)[::-1]
    second = back - back[0] + np.array([-_STRAND_SWING, _SHEET_SPACING, first[-1, 2]])
    # The turn bulges away from the sheet so that each step is still a bond length: two
    # residues on the chord between the strand ends, pushed out along it.
    start, finish = first[-1], second[0]
    chord = finish - start
    span = float(np.linalg.norm(chord))
    along = (span - _BOND) / 2.0
    out = float(np.sqrt(max(_BOND**2 - along**2, 0.0)))
    direction = _unit(chord)
    sideways = _unit(np.cross(direction, [0.0, 0.0, 1.0]) + 1e-9)
    turn = np.stack(
        [
            start + along * direction + out * sideways,
            finish - along * direction + out * sideways,
        ]
    )
    # A loop after the pair, so that the next element does not run straight on from the second
    # strand: in a deposited file the two would then read as one long stretch.
    away = _unit(second[-1] - second[-2])
    tail = np.stack([second[-1] + _BOND * away, second[-1] + _BOND * (2.0 * away + sideways)])
    return np.asarray(np.vstack([first, turn, second, tail]), dtype=float)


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


@dataclass(frozen=True)
class _Plan:
    """What one family is built from. The same for every family unless `vary_shapes` is on."""

    segments: int
    segment_length: int
    packing: str


_PACKINGS = ("globular", "extended", "layered")


def _plan(config: SyntheticStructureConfig, family: int) -> _Plan:
    """One family's plan. Walked rather than drawn, so that neighbouring families differ by
    construction instead of by luck: two families that drew the same plan would be two
    arrangements of the same parts, which is what `vary_shapes` exists to avoid.
    """
    if not config.vary_shapes:
        return _Plan(config.segments, config.segment_length, "globular")
    return _Plan(
        max(config.hairpins, config.segments + family % 3),
        config.segment_length + 5 * ((family // 3) % 2),
        _PACKINGS[family % len(_PACKINGS)],
    )


def _pointing(
    packing: str, index: int, trace: NDArray[np.float64], end: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Where the next element should point, which is what makes one fold's shape its own."""
    if packing == "extended":
        # Carry on the way the chain is already going, so the fold comes out long and thin.
        return _unit(end - trace[0])
    if packing == "layered":
        # Alternate between two directions across the chain's own axis, giving a flat stack.
        across = _unit(np.cross(end - trace[0], [0.0, 0.0, 1.0]) + 1e-9)
        return np.asarray(across if index % 2 else -across, dtype=float)
    return _unit(trace.mean(axis=0) - end)


def _fold(
    generator: np.random.Generator,
    config: SyntheticStructureConfig,
    plan: _Plan | None = None,
) -> tuple[NDArray[np.float64], list[tuple[Element, int, int]]]:
    """Chain secondary structure elements together, each in its own random orientation."""
    built = plan or _Plan(config.segments, config.segment_length, "globular")
    trace = np.zeros((0, 3))
    end = np.zeros(3)
    elements: list[tuple[Element, int, int]] = []
    for index in range(built.segments):
        hairpin = index < config.hairpins
        kind: Element = "strand" if hairpin else ("helix" if generator.random() < 0.5 else "strand")
        rotation = _rotation(generator)
        pointing = _pointing(built.packing, index, trace, end) if index else None
        if pointing is not None:
            rotation = np.asarray(_align_to(rotation[:, 2], pointing) @ rotation, dtype=float)
        shape = _hairpin(built.segment_length) if hairpin else _segment(kind, built.segment_length)
        segment = shape @ rotation.T
        away = pointing if pointing is not None else _unit(generator.normal(size=3))
        start = end + _BOND * away
        placed = segment + start
        if hairpin:
            # Each strand of the pair is its own stated element; the turn between them, and the
            # loop after them, are not.
            elements.append((kind, len(trace) + 1, len(trace) + built.segment_length))
            elements.append(
                (
                    kind,
                    len(trace) + built.segment_length + _TURN + 1,
                    len(trace) + 2 * built.segment_length + _TURN,
                )
            )
        else:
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


def _secondary_block_for(
    pieces: Sequence[tuple[str, str, object, Sequence[tuple[Element, int, int]]]],
) -> str:
    """The helix and strand records, in the categories a deposited entry uses for them.

    One sheet named for the whole entry, because its strands may sit in different chains: that is
    what a deposited sheet spanning two chains looks like.
    """
    helices = [
        (chain, item) for chain, _, _, elements in pieces for item in elements if item[0] == "helix"
    ]
    strands = [
        (chain, item)
        for chain, _, _, elements in pieces
        for item in elements
        if item[0] == "strand"
    ]
    blocks = []
    if helices:
        columns = "\n".join(f"_struct_conf.{column}" for column in _CONF_COLUMNS)
        rows = "\n".join(
            f"HELX_P HELX{index} {chain} {first} {chain} {last}"
            for index, (chain, (_, first, last)) in enumerate(helices, start=1)
        )
        blocks.append(f"#\nloop_\n{columns}\n{rows}\n")
    if strands:
        columns = "\n".join(f"_struct_sheet_range.{column}" for column in _SHEET_COLUMNS)
        rows = "\n".join(
            f"A {index} {chain} {first} {chain} {last}"
            for index, (chain, (_, first, last)) in enumerate(strands, start=1)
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
    return _chains_document(name, [(chain, sequence, trace, list(elements))])


def _chains_document(
    name: str,
    pieces: Sequence[tuple[str, str, NDArray[np.float64], Sequence[tuple[Element, int, int]]]],
) -> str:
    rows = []
    serial = 0
    for chain, sequence, trace, _ in pieces:
        for index, (letter, (x, y, z)) in enumerate(zip(sequence, trace, strict=True), start=1):
            serial += 1
            residue = _THREE_LETTER[letter]
            rows.append(
                f"ATOM {serial} C CA . {residue} {chain} 1 {index} ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 ? {index} {residue} {chain} CA 1"
            )
    columns = "\n".join(f"_atom_site.{column}" for column in _COLUMNS)
    return (
        f"data_{name}\n#\n_entry.id {name}\n"
        "_struct.title 'Synthetic alpha carbon trace, not a real protein'\n"
        + _secondary_block_for(pieces)
        + f"#\nloop_\n{columns}\n"
        + "\n".join(rows)
        + "\n#\n"
    )


def _split_chains(
    sequence: str,
    trace: NDArray[np.float64],
    elements: Sequence[tuple[Element, int, int]],
    boundary: int,
) -> list[tuple[str, str, NDArray[np.float64], list[tuple[Element, int, int]]]]:
    """The same coordinates written as two chains, cut between two elements.

    Nothing about the shape changes: a sheet whose two strands straddle the cut is still a sheet,
    and each half is now a chain whose own strands pair with nothing.
    """
    at = elements[boundary][2]  # the last residue of the element before the cut
    pieces = []
    for letter, first, last in (("A", 1, at), ("B", at + 1, len(sequence))):
        held = [
            (kind, start - first + 1, end - first + 1)
            for kind, start, end in elements
            if start >= first and end <= last
        ]
        pieces.append((letter, sequence[first - 1 : last], trace[first - 1 : last], held))
    return pieces


def _cut_and_rejoin(
    shape: NDArray[np.float64],
    elements: Sequence[tuple[Element, int, int]],
    boundary: int,
    linker: int = 0,
) -> tuple[NDArray[np.float64], list[tuple[Element, int, int]], int, NDArray[np.int64] | None]:
    """The same shape, visited in another order: everything from one element's end comes first.

    With `linker` at 0 the chain is the parent's residues rearranged and nothing else, which is the
    easy end: the two chains describe the same fold exactly. A real permutant joins its old termini
    with a stretch of residues that belongs to neither half, and `linker` adds that many, placed
    along the straight line between them. The fourth value is where each residue came from in the
    parent, with -1 for a linker residue, or None when there is no linker.
    """
    cut = elements[boundary][2]
    total = len(shape)
    moved = [
        (
            kind,
            (first - 1 - cut) % total
            + 1
            + (linker if (first - 1 - cut) % total >= total - cut else 0),
            (last - 1 - cut) % total
            + 1
            + (linker if (last - 1 - cut) % total >= total - cut else 0),
        )
        for kind, first, last in elements
    ]
    stated = sorted(moved, key=lambda item: item[1])
    if not linker:
        return np.vstack([shape[cut:], shape[:cut]]), stated, total - cut + 1, None
    # The old C terminus and the old N terminus are far apart; the linker walks between them.
    start, end = shape[cut - 1 + total - cut], shape[0]
    steps = np.linspace(0.0, 1.0, linker + 2)[1:-1][:, None]
    bridge = start + (end - start) * steps
    order = np.concatenate([np.arange(cut, total), np.full(linker, -1), np.arange(0, cut)]).astype(
        np.int64
    )
    # The cut is where the chain stops following the parent's order, which is the linker's first
    # residue, not the rearranged second half's. That is also all an aligner can see: nothing marks
    # a linker as a linker. Measured over 20 pairs at linker 3, 6 and 12, the engine names this
    # residue exactly.
    return np.vstack([shape[cut:], bridge, shape[:cut]]), stated, total - cut + 1, order


def generate_structures(config: SyntheticStructureConfig) -> SyntheticStructures:
    """Build one fold per family and perturb it into members. One configuration, one dataset."""
    folds = np.random.default_rng(config.seed)
    generator = np.random.default_rng([config.seed, config.cohort_seed])
    documents, truth, cuts, files = {}, {}, {}, []
    for family in range(config.families):
        shape, elements = _fold(folds, config, _plan(config, family))
        ancestor = folds.choice(_RESIDUES, len(shape))
        for member in range(config.members + config.permuted_members + config.split_members):
            permuted = config.members <= member < config.members + config.permuted_members
            split = member >= config.members + config.permuted_members
            trace, stated, join = shape, elements, 0
            order = None
            if permuted:
                # Cut at a different boundary for each permuted member, never at a terminus.
                boundary = (member - config.members) % (len(elements) - 1)
                trace, stated, join, order = _cut_and_rejoin(
                    shape, elements, boundary, config.permutation_linker
                )
            changed = generator.random(len(trace)) < config.substitution_rate
            if order is None:
                letters = np.where(changed, generator.choice(_RESIDUES, len(trace)), ancestor)
            else:
                # The parent's residue where there is one, a drawn residue in the linker. Already
                # in the rejoined order, so this path does not need the roll below.
                carried = np.where(
                    order >= 0, ancestor[order], generator.choice(_RESIDUES, len(order))
                )
                letters = np.where(changed, generator.choice(_RESIDUES, len(trace)), carried)
            noise = generator.normal(0, config.displacement, trace.shape)
            placed = (trace + noise) @ _rotation(generator).T + generator.uniform(-30, 30, 3)
            name = f"SYNS{family:03d}{config.cohort_seed:02d}{member:03d}"
            truth[name] = family
            if permuted:
                cuts[name] = join
                if order is None:
                    letters = np.roll(letters, -(len(trace) - join + 1))
            sequence = "".join(letters)
            held = list(stated) if config.state_secondary else []
            if split and len(held) > 1:
                # Between the two elements in the middle, so a hairpin's strands land either side.
                documents[f"{name}.cif"] = _chains_document(
                    name, _split_chains(sequence, placed, held, len(held) // 2 - 1)
                )
            else:
                documents[f"{name}.cif"] = _document(name, "A", sequence, placed, held)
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
    return SyntheticStructures(manifest, documents, truth, cuts)
