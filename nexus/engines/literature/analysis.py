"""Counting over bibliographic records. Nothing is generated or summarised."""

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise

from scipy import stats

from nexus.datasets.records import LiteratureRecord
from nexus.engines.clustering import pairs_within, single_linkage

# Words that carry no subject matter. Kept short and visible on purpose: a long hidden stop
# word list quietly decides what a corpus appears to be about.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "however",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "over",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "up",
        "use",
        "used",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "study",
        "studies",
        "results",
        "result",
        "method",
        "methods",
        "conclusion",
        "conclusions",
        "background",
        "objective",
        "objectives",
        "purpose",
        "significance",
        "analysis",
        "data",
        "patients",
        "group",
        "groups",
        "both",
        "also",
        "between",
        "among",
        "after",
        "before",
        "during",
        "per",
        "was",
        "were",
        "been",
        "being",
    ]
)
_WORD = re.compile(r"[a-z][a-z0-9'-]{2,}")


def tokenise(text: str, stop_words: frozenset[str]) -> list[str]:
    """Lower-case words of three letters or more, minus stop words."""
    return [word for word in _WORD.findall(text.casefold()) if word not in stop_words]


def _terms(record: LiteratureRecord, stop_words: frozenset[str], bigrams: bool) -> set[str]:
    """Distinct terms in one record. Title and abstract are split separately so no bigram spans the
    two.
    """
    found: set[str] = set()
    for field in (record.title, record.abstract):
        words = tokenise(field, stop_words)
        found |= set(words)
        if bigrams:
            found |= {f"{first} {second}" for first, second in pairwise(words)}
    return found


def term_counts(
    records: Sequence[LiteratureRecord],
    *,
    stop_words: frozenset[str] = STOP_WORDS,
    bigrams: bool = True,
) -> Counter[str]:
    """Records containing each term, not total uses."""
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(_terms(record, stop_words, bigrams))
    return counts


def counts_by_period(
    records: Sequence[LiteratureRecord],
    split_year: int,
    *,
    stop_words: frozenset[str] = STOP_WORDS,
    bigrams: bool = True,
) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Counts overall, before `split_year` and after. One pass, as tokenising is slow."""
    total: Counter[str] = Counter()
    earlier: Counter[str] = Counter()
    recent: Counter[str] = Counter()
    for record in records:
        terms = _terms(record, stop_words, bigrams)
        total.update(terms)
        (recent if record.year >= split_year else earlier).update(terms)
    return total, earlier, recent


def shares(
    records: Sequence[LiteratureRecord],
    terms: Iterable[str],
    *,
    stop_words: frozenset[str] = STOP_WORDS,
    bigrams: bool = True,
) -> dict[str, float]:
    wanted = set(terms)
    if not records:
        return dict.fromkeys(wanted, 0.0)
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(_terms(record, stop_words, bigrams) & wanted)
    return {term: counts[term] / len(records) for term in wanted}


def median_year(records: Sequence[LiteratureRecord]) -> int:
    """The year that splits the records in half."""
    years = sorted(record.year for record in records)
    return years[len(years) // 2]


def duplicate_groups(records: Sequence[LiteratureRecord]) -> list[tuple[str, list[str]]]:
    """Same DOI or same title."""
    groups: list[tuple[str, list[str]]] = []
    by_doi: dict[str, list[str]] = {}
    by_title: dict[str, list[str]] = {}
    for record in records:
        if record.doi:
            by_doi.setdefault(record.doi.casefold(), []).append(record.record_id)
        by_title.setdefault(_normalise(record.title), []).append(record.record_id)
    groups.extend(
        ("the same DOI", sorted(members)) for members in by_doi.values() if len(members) > 1
    )
    seen = {tuple(sorted(members)) for _, members in groups}
    groups.extend(
        ("the same title", sorted(members))
        for members in by_title.values()
        if len(members) > 1 and tuple(sorted(members)) not in seen
    )
    return sorted(groups, key=lambda item: (item[0], item[1]))


def _normalise(title: str) -> str:
    return " ".join(_WORD.findall(title.casefold()))


def linked_records(
    records: Sequence[LiteratureRecord], minimum_shared: int
) -> Iterator[tuple[str, str]]:
    """Pairs of records sharing at least `minimum_shared` authors. Linking by name would merge
    different people.
    """
    seen: dict[str, list[str]] = {}
    for record in records:
        people = set(record.people)
        shared = Counter(other for name in people for other in seen.get(name, ()))
        for other, count in shared.items():
            if count >= minimum_shared:
                yield other, record.record_id
        for name in people:
            seen.setdefault(name, []).append(record.record_id)


@dataclass(frozen=True)
class Coauthorship:
    """A group of records joined by shared authors, and how much of it is joined directly."""

    members: tuple[str, ...]
    authors: list[str]
    pairs: int
    pairs_linked: int


def coauthorships(records: Sequence[LiteratureRecord], minimum_shared: int) -> list[Coauthorship]:
    """Largest first. The pair counts are what separate a team from a chain of teams."""
    people = {record.record_id: set(record.people) for record in records}
    linked = {
        pair if pair[0] <= pair[1] else (pair[1], pair[0])
        for pair in linked_records(records, minimum_shared)
    }
    groups = []
    for members in single_linkage(pair for pair in linked):
        counts = Counter(name for identifier in members for name in people[identifier])
        pairs = pairs_within(members)
        groups.append(
            Coauthorship(
                members=tuple(members),
                authors=sorted(counts, key=lambda name: (-counts[name], name)),
                pairs=len(pairs),
                pairs_linked=sum(pair in linked for pair in pairs),
            )
        )
    return groups


def coauthor_groups(
    records: Sequence[LiteratureRecord], minimum_shared: int
) -> list[tuple[int, list[str]]]:
    """Most frequent first."""
    return [(len(group.members), group.authors) for group in coauthorships(records, minimum_shared)]


def year_span(records: Iterable[LiteratureRecord]) -> tuple[int, int]:
    years = [record.year for record in records]
    return min(years), max(years)


def term_links(
    records: Sequence[LiteratureRecord],
    chosen: Sequence[str],
    *,
    stop_words: frozenset[str] = STOP_WORDS,
    bigrams: bool = True,
    minimum_records: int = 3,
    minimum_strength: float = 0.1,
) -> list[tuple[str, str, int, float]]:
    """Terms that appear in the same records, by Jaccard index.

    Skips pairs like "lung" and "lung cancer", which always go together.
    """
    holders = {term: set[int]() for term in chosen}
    for index, record in enumerate(records):
        for term in _terms(record, stop_words, bigrams) & holders.keys():
            holders[term].add(index)
    links = []
    for first, second in combinations(chosen, 2):
        if _overlapping(first, second):
            continue
        left, right = holders[first], holders[second]
        both = len(left & right)
        either = len(left | right)
        strength = both / either if either else 0.0
        if both >= minimum_records and strength >= minimum_strength:
            links.append((first, second, both, strength))
    return sorted(links, key=lambda link: (-link[3], -link[2], link[0], link[1]))


def _overlapping(first: str, second: str) -> bool:
    """One term is a word of the other."""
    return bool(set(first.split()) & set(second.split()))


def changed_shares(
    terms: Sequence[tuple[str, int, int]], earlier: int, recent: int
) -> dict[str, tuple[float, float]]:
    """Per term, the chance of its before-and-after counts if the years told us nothing.

    A share taken over thirty records moves five points when one record moves, so a bare
    threshold on the change calls most of a small corpus rising. Each term is a 2x2 table of
    records with and without it, before and after the split, and the answers are corrected over
    all the terms counted together.
    """
    if not terms or earlier < 1 or recent < 1:
        return {}
    chances = [
        float(
            stats.fisher_exact(
                [[before, earlier - before], [after, recent - after]], alternative="two-sided"
            ).pvalue
        )
        for _, before, after in terms
    ]
    corrected = stats.false_discovery_control(chances)
    return {
        term: (chance, float(adjusted))
        for (term, _, _), chance, adjusted in zip(terms, chances, corrected, strict=True)
    }
