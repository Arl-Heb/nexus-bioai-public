"""Read protein FASTA files."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import DatasetManifest, FileRole

STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
# Ambiguity codes, plus the rare amino acids selenocysteine (U) and pyrrolysine (O).
_OTHER_RESIDUES = frozenset("BJOUXZ")
_NUCLEOTIDES = frozenset("ACGTUN")
_SUFFIXES = {".fasta", ".fa", ".faa"}
_MAX_SEQUENCES = 100_000
# The longest known protein, titin, has about 35,000 residues.
_MAX_LENGTH = 100_000


class SequenceSummary(BaseModel):
    kind: Literal["protein_sequences"] = "protein_sequences"
    sequence_count: int
    residue_count: int
    shortest: int
    longest: int


@dataclass(frozen=True)
class ProteinSequence:
    """`identifier` is the first word of the header, `description` the rest."""

    identifier: str
    description: str
    residues: str

    @property
    def is_standard(self) -> bool:
        return STANDARD_RESIDUES.issuperset(self.residues)


SequenceCheck = DatasetCheck[list[ProteinSequence], SequenceSummary]


def _parse(text: str, check: SequenceCheck) -> list[ProteinSequence]:
    records: list[tuple[str, list[str]]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if line.startswith(">"):
            records.append((line[1:].strip(), []))
        elif line and not records:
            check.error("not_fasta", f"Line {number}: expected a header that starts with '>'")
            return []
        elif line:
            records[-1][1].append(line)
    sequences = []
    for header, lines in records:
        identifier, _, description = header.partition(" ")
        # Lower case marks masked regions, and a final * marks the stop codon.
        residues = "".join("".join(lines).split()).upper().removesuffix("*")
        sequences.append(ProteinSequence(identifier, description.strip(), residues))
    return sequences


def _check_records(sequences: list[ProteinSequence], check: SequenceCheck) -> None:
    if any(not item.identifier for item in sequences):
        check.error("missing_identifiers", "Some sequences have no identifier")
    seen: set[str] = set()
    repeated = []
    for item in sequences:
        if item.identifier in seen:
            repeated.append(item.identifier)
        seen.add(item.identifier)
    if repeated:
        check.error("duplicate_identifiers", f"Repeated identifiers: {examples(repeated)}")

    allowed = STANDARD_RESIDUES | _OTHER_RESIDUES
    empty = [item.identifier for item in sequences if not item.residues]
    invalid = [item.identifier for item in sequences if not allowed.issuperset(item.residues)]
    too_long = [item.identifier for item in sequences if len(item.residues) > _MAX_LENGTH]
    if empty:
        check.error("empty_sequences", f"Sequences without residues: {examples(empty)}")
    if invalid:
        check.error(
            "invalid_residues",
            f"Sequences with gaps, stops or unknown characters: {examples(invalid)}",
        )
    if too_long:
        check.error("too_long", f"Longer than {_MAX_LENGTH} residues: {examples(too_long)}")
    if not check.errors and all(_NUCLEOTIDES.issuperset(item.residues) for item in sequences):
        check.error("nucleotides", "These look like nucleotide sequences, not proteins")

    ambiguous = [item.identifier for item in sequences if not item.is_standard]
    if ambiguous and not invalid:
        check.warn("non_standard_residues", f"Non-standard residues in: {examples(ambiguous)}")
    distinct = len({item.residues for item in sequences})
    if distinct < len(sequences):
        check.warn(
            "identical_sequences",
            f"{len(sequences) - distinct} sequences repeat another one under a different name",
        )


def check_sequences(manifest: DatasetManifest, paths: Mapping[str, Path]) -> SequenceCheck:
    check = SequenceCheck()
    name = manifest.file(FileRole.PROTEIN_SEQUENCES).name
    if Path(name).suffix.lower() not in _SUFFIXES:
        check.error("unsupported_format", f"{name}: use .fasta, .fa or .faa")
        return check
    try:
        text = paths[name].read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        check.error("not_utf8", f"{name}: the file is not UTF-8 text")
        return check
    if text.count("\n>") >= _MAX_SEQUENCES:
        check.error("too_many", f"{name}: more than {_MAX_SEQUENCES} sequences")
        return check
    sequences = _parse(text, check)
    if not sequences:
        if not check.errors:
            check.error("empty_table", f"{name}: the file has no sequences")
        return check
    _check_records(sequences, check)
    declared = manifest.study.sample_count
    if declared is not None and declared != len(sequences):
        check.error(
            "sample_count", f"Manifest declares {declared} sequences, found {len(sequences)}"
        )
    lengths = [len(item.residues) for item in sequences]
    check.summary = SequenceSummary(
        sequence_count=len(sequences),
        residue_count=sum(lengths),
        shortest=min(lengths),
        longest=max(lengths),
    )
    if not check.errors:
        check.data = sequences
    return check


def load_sequences(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[ProteinSequence]:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_sequences(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "The dataset failed validation", [issue.model_dump() for issue in check.errors]
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data
