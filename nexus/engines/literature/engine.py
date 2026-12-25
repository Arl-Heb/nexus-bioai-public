"""The literature engine. Every identifier in a report comes from a row of the dataset."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.datasets.records import LiteratureRecord, load_records
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.literature.analysis import (
    STOP_WORDS,
    changed_shares,
    coauthorships,
    counts_by_period,
    duplicate_groups,
    median_year,
    term_links,
    year_span,
)
from nexus.engines.literature.schemas import (
    CoauthorGroup,
    DuplicateGroup,
    LiteratureConfig,
    LiteratureResult,
    NamedCount,
    SubjectCount,
    TermCount,
    TermLink,
    YearCount,
)
from nexus.engines.reporting import (
    BANNER,
    agree,
    bullets,
    dataset_section,
    escape,
    many,
    number,
    reproducibility_section,
    table,
)

_REPORTED_ROWS = 50
_REPORTED_CITATIONS = 200
_REPORTED_GROUPS = 25
# A co-occurrence network of more than about forty terms is a hairball: every reader sees the
# same dense blob whatever the corpus is. The links are capped so one term cannot fill it.
_NETWORK_TERMS = 40
_NETWORK_LINKS = 200
_NAMED_MEMBERS = 5
# One team rarely writes a tenth of a large corpus, so a group that size is probably several.
_MERGED_SHARE = 0.1
_MERGED_RECORDS = 100
_RISING = 0.05
_RISING_Q = 0.05
LIMITATIONS = [
    "This is a count of what the records say. Nothing is summarised, assessed or read for "
    "meaning, and the engine cannot tell a strong study from a weak one.",
    "The records are whatever the connector's query returned. A different query returns a "
    "different corpus, and what a search misses is invisible here.",
    "Repositories index unevenly: an abstract may be missing, an author name may be written "
    "several ways, and the same article can appear as a preprint and a published version.",
    "Terms are words and word pairs. They do not know synonyms, abbreviations or negation, so a "
    "paper reporting that a treatment does not work counts towards that treatment's term.",
    "A term that rises between two halves of a corpus says what people wrote about, not what is "
    "true. Attention and evidence are not the same thing.",
    "Authors are matched by their ORCID where the record gives one and by exact name otherwise. "
    "Without an ORCID, two spellings are two people and two people with one name are counted as "
    "one author. Co-authorship groups join records rather than names, so it takes several shared "
    "names, not one, to join two teams by mistake; that still happens with common names, and more "
    "often when the records give initials instead of full names. Only a small share of PubMed "
    "authors carry an ORCID, so most of a corpus still rests on names.",
    "Nothing here is a literature review. A review reads the papers.",
]


def _named_counts(
    records: Sequence[LiteratureRecord], names: Sequence[Sequence[str]], limit: int
) -> list[NamedCount]:
    """Records per name, with the years."""
    counts: Counter[str] = Counter()
    years: dict[str, list[int]] = {}
    for record, group in zip(records, names, strict=True):
        for name in set(group):
            if not name:
                continue
            counts[name] += 1
            years.setdefault(name, []).append(record.year)
    return [
        NamedCount(
            name=name,
            record_count=count,
            first_year=min(years[name]),
            last_year=max(years[name]),
        )
        for name, count in counts.most_common(limit)
    ]


def _subject_lines(parsed: LiteratureResult) -> list[str]:
    if not parsed.subjects:
        return []
    return [
        "## Subjects a person assigned",
        "",
        f"{parsed.indexed_records} of {parsed.record_count} records carry terms from a "
        "controlled vocabulary. The shares below are of those records, not of the corpus: a "
        "record the indexers have not reached carries no terms at all, and recent records are "
        "the ones most often still waiting. 'Main subject' counts the records where the "
        "indexer marked the term as what the paper is about rather than something it mentions.",
        "",
        *table(
            ["Subject", "Records", "Share of indexed", "Main subject"],
            [
                [
                    escape(item.term),
                    str(item.record_count),
                    f"{item.share:.0%}",
                    str(item.major_count),
                ]
                for item in parsed.subjects[:_REPORTED_ROWS]
            ],
        ),
        "",
    ]


def _subjects(indexed: Sequence[LiteratureRecord], limit: int) -> list[SubjectCount]:
    """Subject headings, as a share of indexed records only. New papers often aren't indexed yet."""
    if not indexed:
        return []
    counts: Counter[str] = Counter()
    major: Counter[str] = Counter()
    for record in indexed:
        counts.update(set(record.mesh_terms))
        major.update(set(record.mesh_major_terms))
    return [
        SubjectCount(
            term=term,
            record_count=count,
            major_count=major[term],
            share=count / len(indexed),
        )
        for term, count in counts.most_common(limit)
    ]


class LiteratureEngine:
    kind: ClassVar[str] = "literature_profile"
    modality: ClassVar[Modality] = Modality.LITERATURE
    config_type: ClassVar[type[EngineConfig]] = LiteratureConfig
    result_type: ClassVar[type[BaseModel]] = LiteratureResult

    def run(self, config: LiteratureConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        records = load_records(inputs.manifest, inputs.files, reading)
        stop_words = STOP_WORDS | {word.casefold() for word in config.extra_stop_words}
        earliest, latest = year_span(records)
        split = config.split_year if config.split_year is not None else median_year(records)
        recent = [record for record in records if record.year >= split]
        earlier = [record for record in records if record.year < split]

        inputs.report_stage("counting")
        per_year = Counter(record.year for record in records)
        journals = _named_counts(
            records, [[record.journal] for record in records], config.reported_journals
        )
        authors = _named_counts(
            records, [record.people for record in records], config.reported_authors
        )

        inputs.report_stage("terms")
        counts, earlier_counts, recent_counts = counts_by_period(
            records, split, stop_words=stop_words, bigrams=config.include_bigrams
        )
        common = [
            (term, count)
            for term, count in counts.most_common()
            if count >= config.minimum_term_count
        ]
        counted = common[: config.reported_terms * 4]
        chances = changed_shares(
            [(term, earlier_counts[term], recent_counts[term]) for term, _ in counted],
            len(earlier),
            len(recent),
        )
        terms = [
            TermCount(
                term=term,
                record_count=count,
                share=count / len(records),
                earlier_share=earlier_counts[term] / len(earlier) if earlier else 0.0,
                recent_share=recent_counts[term] / len(recent) if recent else 0.0,
                change=(recent_counts[term] / len(recent) if recent else 0.0)
                - (earlier_counts[term] / len(earlier) if earlier else 0.0),
                change_p_value=chances.get(term, (None, None))[0],
                change_q_value=chances.get(term, (None, None))[1],
            )
            for term, count in counted
        ]
        # Both tests, not either: the change has to be big enough to mean something to a reader
        # and bigger than the counts alone would give. On sixty records the threshold on its own
        # called seventeen terms of twenty rising with nothing planted.
        rising = sorted(
            (
                item
                for item in terms
                if item.change >= _RISING
                and (item.change_q_value is None or item.change_q_value < _RISING_Q)
            ),
            key=lambda item: -item.change,
        )

        # The network is drawn over the terms a reader actually sees, so it cannot show a pair
        # of terms the rest of the report never mentions.
        links = term_links(
            records,
            [item.term for item in terms[:_NETWORK_TERMS]],
            stop_words=stop_words,
            bigrams=config.include_bigrams,
        )

        inputs.report_stage("records")
        duplicates = [
            DuplicateGroup(reason=reason, records=members)
            for reason, members in duplicate_groups(records)
        ]
        groups = coauthorships(records, config.minimum_shared_authors)

        indexed = [record for record in records if record.mesh_terms]
        subjects = _subjects(indexed, config.reported_terms)

        warnings = list(reading)
        if not earlier or not recent:
            warnings.append(
                f"Every record is on one side of {split}, so no term change could be measured."
            )
        if duplicates:
            warnings.append(
                f"{len(duplicates)} groups of records look like the same article. Counts treat "
                "them as separate records."
            )
        if indexed and len(indexed) < len(records):
            latest_indexed = max(record.year for record in indexed)
            warnings.append(
                f"{len(records) - len(indexed)} of {len(records)} records carry no indexing "
                f"terms, the most recent indexed record being from {latest_indexed}. Indexing "
                "lags publication, so a subject count describes the indexed part of the corpus."
            )
        without_authors = sum(1 for record in records if not record.authors)
        if without_authors:
            warnings.append(
                f"{without_authors} records list no author, so they are missing from the author "
                "and co-authorship counts."
            )
        initials_only = sum(
            1 for record in records if record.authors and not record.author_full_names
        )
        if initials_only:
            warnings.append(
                f"{initials_only} records give authors by initials only, so different people with "
                "the same surname and initials are counted as one. Fetching the corpus again with "
                "`nexus fetch-pubmed` adds full names."
            )
        with_orcid = sum(1 for record in records if any(record.author_orcids))
        if with_orcid:
            named_people = sum(len(record.people) for record in records)
            identified = sum(
                1 for record in records for handle in record.people if handle.startswith("orcid:")
            )
            warnings.append(
                f"{with_orcid} of {len(records)} records carry at least one ORCID, covering "
                f"{identified} of {named_people} author slots. Those authors are told apart by "
                "their ORCID, which survives a change of name and a shared one; the rest are still "
                "matched by name."
            )
        largest = max(groups, key=lambda group: len(group.members), default=None)
        if largest and len(largest.members) >= max(_MERGED_RECORDS, _MERGED_SHARE * len(records)):
            warnings.append(
                f"The largest co-authorship group holds {len(largest.members)} of {len(records)} "
                f"records, which is probably several teams rather than one; "
                f"{largest.pairs_linked} of its {largest.pairs} record pairs share authors "
                "themselves, and the rest are in it through a path of shared authors. Raise "
                f"minimum_shared_authors above {config.minimum_shared_authors} to separate them. "
                "Namesakes written as one author join teams this way too."
            )
        return EngineOutput(
            LiteratureResult(
                record_count=len(records),
                with_abstract=sum(1 for record in records if record.abstract),
                earliest_year=earliest,
                latest_year=latest,
                split_year=split,
                recent_records=len(recent),
                sources=sorted({record.source for record in records}),
                per_year=[
                    YearCount(year=year, record_count=per_year[year]) for year in sorted(per_year)
                ],
                journals=journals,
                authors=authors,
                indexed_records=len(indexed),
                subjects=subjects,
                terms=terms[: config.reported_terms],
                rising_terms=rising[: config.reported_terms],
                term_links=[
                    TermLink(first=first, second=second, record_count=both, strength=strength)
                    for first, second, both, strength in links[:_NETWORK_LINKS]
                ],
                duplicates=duplicates[:_REPORTED_ROWS],
                duplicate_group_count=len(duplicates),
                coauthor_groups=[
                    CoauthorGroup(
                        author_count=len(group.authors),
                        record_count=len(group.members),
                        record_pairs=group.pairs,
                        record_pairs_sharing_authors=group.pairs_linked,
                        authors=group.authors[:_REPORTED_ROWS],
                    )
                    for group in groups[:_REPORTED_ROWS]
                ],
                coauthor_group_count=len(groups),
                largest_coauthor_group=max((len(group.authors) for group in groups), default=0),
                citations=[
                    self._citation(record) for record in sorted(records, key=lambda r: -r.year)
                ][:_REPORTED_CITATIONS],
                methods=[
                    "Counts: records per year, per journal and per author, from the registered "
                    "table",
                    f"Terms: words and{'' if config.include_bigrams else ' no'} word pairs from "
                    f"titles and abstracts, counted once per record, with {len(stop_words)} stop "
                    f"words removed and terms in fewer than {config.minimum_term_count} records "
                    "left out",
                    f"Change: the share of records containing a term from {split} on, minus the "
                    "share before it",
                    "Duplicates: records sharing a DOI, or a title after punctuation is ignored",
                    f"Co-authorship: records sharing at least {config.minimum_shared_authors} "
                    "authors, grouped by single linkage; authors by full name where the record "
                    "has it",
                ],
                warnings=warnings,
                limitations=LIMITATIONS,
            )
        )

    def _citation(self, record: LiteratureRecord) -> str:
        authors = ", ".join(record.authors[:3])
        if len(record.authors) > 3:
            authors += " and others"
        parts = [part for part in (authors, record.title, record.journal, str(record.year)) if part]
        reference = f"{record.source}:{record.record_id}"
        if record.doi:
            reference += f", doi:{record.doi}"
        return ". ".join(parts) + f" [{reference}]"

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = LiteratureResult.model_validate(result)
        lines = [
            "# Literature report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Corpus",
            "",
            *bullets(
                [
                    f"{parsed.record_count} records from {', '.join(parsed.sources)}, "
                    f"{parsed.earliest_year} to {parsed.latest_year}",
                    f"{many(parsed.with_abstract, 'record')} "
                    f"{agree(parsed.with_abstract, 'has', 'have')} an abstract",
                    f"{many(parsed.recent_records, 'record')} "
                    f"{agree(parsed.recent_records, 'is', 'are')} from {parsed.split_year} on",
                    f"{parsed.coauthor_group_count} co-authorship groups, the largest with "
                    f"{parsed.largest_coauthor_group} authors",
                ]
            ),
            "## Records per year",
            "",
            *table(
                ["Year", "Records"],
                [[str(item.year), str(item.record_count)] for item in parsed.per_year],
            ),
            "## Journals",
            "",
            *table(
                ["Journal", "Records", "First", "Last"],
                [
                    [
                        escape(item.name),
                        str(item.record_count),
                        str(item.first_year),
                        str(item.last_year),
                    ]
                    for item in parsed.journals[:_REPORTED_ROWS]
                ],
            ),
            "## Authors",
            "",
            *table(
                ["Author", "Records", "First", "Last"],
                [
                    [
                        escape(item.name),
                        str(item.record_count),
                        str(item.first_year),
                        str(item.last_year),
                    ]
                    for item in parsed.authors[:_REPORTED_ROWS]
                ],
            ),
            "## Co-authorship groups",
            "",
            "Records joined by shared authors, directly or through another record in the group, "
            "with their most frequent members. Where few of a group's record pairs share authors "
            "themselves, it is a chain of teams rather than one team.",
            "",
            *table(
                ["Records", "Authors", "Pairs sharing authors", "Most frequent"],
                [
                    [
                        str(group.record_count),
                        str(group.author_count),
                        f"{group.record_pairs_sharing_authors} of {group.record_pairs}",
                        escape("; ".join(group.authors[:_NAMED_MEMBERS])),
                    ]
                    for group in parsed.coauthor_groups[:_REPORTED_GROUPS]
                ],
            ),
            *_subject_lines(parsed),
            "## Terms",
            "",
            *table(
                ["Term", "Records", "Share", "Before", "From " + str(parsed.split_year), "Change"],
                [
                    [
                        escape(item.term),
                        str(item.record_count),
                        f"{item.share:.0%}",
                        f"{item.earlier_share:.0%}",
                        f"{item.recent_share:.0%}",
                        number(item.change * 100, 1),
                    ]
                    for item in parsed.terms[:_REPORTED_ROWS]
                ],
            ),
            "## Terms that rose",
            "",
            f"Terms whose share of records rose by at least {_RISING:.0%} from "
            f"{parsed.split_year} on, and by more than the counts alone would give: each term's "
            f"records before and after are compared by Fisher's exact test, corrected over every "
            f"term counted, and a rise is reported at q below {_RISING_Q:g}. A share taken over a "
            "few dozen records moves five points when one record moves, which is why both are "
            "asked for. A rise in attention is not evidence.",
            "",
            *table(
                ["Term", "Before", "From " + str(parsed.split_year), "Change", "q"],
                [
                    [
                        escape(item.term),
                        f"{item.earlier_share:.0%}",
                        f"{item.recent_share:.0%}",
                        number(item.change * 100, 1),
                        number(item.change_q_value),
                    ]
                    for item in parsed.rising_terms[:_REPORTED_ROWS]
                ],
            ),
            "## Terms that appear together",
            "",
            f"{many(len(parsed.term_links), 'pair')} of the terms above appear in the same "
            "title or abstract, strongest first. Strength is the share of the records holding "
            "either term that hold both. Two terms in one abstract is not a relationship "
            "between them."
            + (
                f" The {_REPORTED_ROWS} strongest are below."
                if len(parsed.term_links) > _REPORTED_ROWS
                else ""
            ),
            "",
            *table(
                ["Term", "Term", "Records with both", "Strength"],
                [
                    [
                        escape(link.first),
                        escape(link.second),
                        str(link.record_count),
                        number(link.strength, 2),
                    ]
                    for link in parsed.term_links[:_REPORTED_ROWS]
                ],
            ),
            "## Records that look like duplicates",
            "",
            *(
                [
                    f"{many(parsed.duplicate_group_count, 'group')} of records look like the "
                    f"same work; the first {len(parsed.duplicates)} are below.",
                    "",
                ]
                if len(parsed.duplicates) < parsed.duplicate_group_count
                else []
            ),
            *bullets(
                [
                    f"{escape(', '.join(group.records))}: {group.reason}"
                    for group in parsed.duplicates
                ]
                or ["None found."]
            ),
            "## Citations",
            "",
            f"Every record in the dataset, newest first, at most {_REPORTED_CITATIONS} shown. "
            "Each line is built from that record's own fields.",
            "",
            *bullets(escape(citation) for citation in parsed.citations),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)
