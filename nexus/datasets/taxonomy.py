"""Read lineage names (Greengenes, SILVA and MGnify prefixes) and sum a table to one rank.

A taxon with no name at that rank is summed under its deepest known ancestor, never dropped or
pooled as "unassigned". Names aren't checked against a reference.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")
"""The ranks a lineage is read at, outermost first. Kingdom is folded into domain, which is
what the references themselves do: Greengenes' ``k__Bacteria`` and MGnify's ``sk__Bacteria``
name the same thing."""

# The prefixes each rank is written with, across the references this reads.
_PREFIXES: dict[str, tuple[str, ...]] = {
    "domain": ("sk__", "d__", "k__", "D_0__"),
    "phylum": ("p__", "D_1__"),
    "class": ("c__", "D_2__"),
    "order": ("o__", "D_3__"),
    "family": ("f__", "D_4__"),
    "genus": ("g__", "D_5__"),
    "species": ("s__", "D_6__"),
}
_PREFIXED = re.compile(r"^(sk__|d__|k__|p__|c__|o__|f__|g__|s__|D_\d+__)")
# A name that says the reference could not place the taxon, rather than naming it.
_UNNAMED = {"", "unassigned", "unclassified", "uncultured", "unknown", "na", "none"}


@dataclass(frozen=True)
class Lineage:
    """A rank the name doesn't reach is None."""

    names: dict[str, str | None]
    original: str

    def at(self, rank: str) -> str | None:
        return self.names.get(rank)

    def deepest(self) -> tuple[str, str] | None:
        """Rank and name."""
        found = [(rank, self.names[rank]) for rank in RANKS if self.names.get(rank)]
        if not found:
            return None
        rank, name = found[-1]
        return rank, str(name)


@dataclass
class Aggregation:
    counts: pd.DataFrame
    rank: str
    taxa_before: int
    taxa_after: int
    unplaced_taxa: int = 0
    """Columns of the original table with no name at the rank."""
    unplaced_reads: int = 0
    unplaced_groups: list[str] = field(default_factory=list)
    """The names given to the groups those columns were summed into."""


def parse_lineage(name: str) -> Lineage | None:
    """None if it isn't a lineage. "unclassified" and "uncultured" count as no name."""
    text = str(name).strip()
    if ";" not in text:
        return None
    levels = [level.strip() for level in text.split(";")]
    if not any(_PREFIXED.match(level) for level in levels):
        return None
    names: dict[str, str | None] = dict.fromkeys(RANKS)
    for level in levels:
        for rank, prefixes in _PREFIXES.items():
            matched = next((prefix for prefix in prefixes if level.startswith(prefix)), None)
            if matched is None:
                continue
            value = level[len(matched) :].strip().strip('"')
            if value.lower().strip("_ ") in _UNNAMED:
                continue
            names[rank] = value
            break
    return Lineage(names=names, original=text)


def lineages_of(names: Sequence[str]) -> dict[str, Lineage | None]:
    """Keeps the ones that didn't parse, so the caller can report them."""
    return {str(name): parse_lineage(str(name)) for name in names}


def group_name(lineage: Lineage, rank: str) -> str:
    """The name at this rank, or "unplaced <ancestor>"."""
    named = lineage.at(rank)
    if named:
        return named
    # Only higher ranks count. Patchy references do have a species with no genus.
    above = [lineage.at(step) for step in RANKS[: RANKS.index(rank)] if lineage.at(step)]
    if not above:
        return f"unplaced (no rank above {rank})"
    return f"unplaced {above[-1]} ({rank})"


def aggregate(counts: pd.DataFrame, rank: str) -> Aggregation:
    """Keeps every read. Raises ValueError if any name isn't a lineage; summing only some would be
    wrong.
    """
    if rank not in RANKS:
        raise ValueError(f"{rank!r} is not a rank: use one of {', '.join(RANKS)}")
    read = lineages_of(list(counts.columns))
    unreadable = [name for name, lineage in read.items() if lineage is None]
    if unreadable:
        shown = ", ".join(repr(name) for name in unreadable[:3])
        raise ValueError(
            f"{len(unreadable)} of {len(read)} taxon names are not lineages, so the table "
            f"cannot be summed to {rank}: {shown}. A lineage looks like "
            "'sk__Bacteria;p__Firmicutes;g__Lactobacillus'."
        )
    groups: dict[str, list[str]] = {}
    unplaced: list[str] = []
    for name, lineage in read.items():
        if lineage is None:  # pragma: no cover - refused above, kept so the types hold
            continue
        into = group_name(lineage, rank)
        groups.setdefault(into, []).append(name)
        if not lineage.at(rank):
            unplaced.append(name)
    summed = pd.DataFrame(
        {into: counts[members].sum(axis=1) for into, members in sorted(groups.items())},
        index=counts.index,
    )
    unplaced_groups = sorted({group_name(read[name], rank) for name in unplaced})  # type: ignore[arg-type]
    return Aggregation(
        counts=summed,
        rank=rank,
        taxa_before=len(counts.columns),
        taxa_after=len(summed.columns),
        unplaced_taxa=len(unplaced),
        unplaced_reads=int(counts[unplaced].to_numpy().sum()) if unplaced else 0,
        unplaced_groups=unplaced_groups,
    )
