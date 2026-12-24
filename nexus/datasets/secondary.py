"""Helices and strands as the mmCIF file states them."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

HELIX = "H"
STRAND = "E"
OTHER = "-"
# Records whose conf_type_id begins with one of these. The mmCIF dictionary spells
# helices HELX_P (protein) and HELX_RH_AL_P and so on for the particular kinds.
_HELIX_TYPES = ("HELX",)
_STRAND_TYPES = ("STRN", "SHEET")


def _column(data: Mapping[str, object], *names: str) -> list[str] | None:
    """The first of these columns that exists."""
    for name in names:
        if name in data:
            value = data[name]
            if isinstance(value, list):
                return [str(item) for item in value]
            return [str(value)]
    return None


def _ranges(
    data: Mapping[str, object], prefix: str, code: str, types: Sequence[str] | None
) -> list[tuple[str, int, int, str]]:
    """Chain, first residue, last residue, code."""
    chains = _column(data, f"{prefix}.beg_auth_asym_id", f"{prefix}.beg_label_asym_id")
    starts = _column(data, f"{prefix}.beg_auth_seq_id", f"{prefix}.beg_label_seq_id")
    ends = _column(data, f"{prefix}.end_auth_seq_id", f"{prefix}.end_label_seq_id")
    if chains is None or starts is None or ends is None:
        return []
    kinds = _column(data, f"{prefix}.conf_type_id") if types is not None else None
    found = []
    for index, (chain, start, end) in enumerate(zip(chains, starts, ends, strict=False)):
        if types is not None and kinds is not None:
            kind = kinds[index] if index < len(kinds) else ""
            if not any(kind.upper().startswith(wanted) for wanted in types):
                continue
        try:
            first, last = int(start), int(end)
        except ValueError:
            # A range whose numbering is not stated says nothing about any residue.
            continue
        found.append((chain, first, last, code))
    return found


def stated_secondary(path: Path) -> dict[str, dict[int, str]] | None:
    """Code per residue, per chain. If records overlap, the first one wins."""
    data = MMCIF2Dict(str(path))
    ranges = [
        *_ranges(data, "_struct_conf", HELIX, _HELIX_TYPES),
        *_ranges(data, "_struct_conf", STRAND, _STRAND_TYPES),
        *_ranges(data, "_struct_sheet_range", STRAND, None),
    ]
    if not ranges:
        return None
    stated: dict[str, dict[int, str]] = {}
    for chain, first, last, code in ranges:
        residues = stated.setdefault(chain, {})
        for number in range(first, last + 1):
            residues.setdefault(number, code)
    return stated


def code_string(numbers: Sequence[int], stated: Mapping[int, str]) -> str:
    return "".join(stated.get(number, OTHER) for number in numbers)
