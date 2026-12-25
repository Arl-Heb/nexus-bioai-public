from pydantic import BaseModel, Field

from nexus.engines.base import EngineConfig


class LiteratureConfig(EngineConfig):
    minimum_term_count: int = Field(
        default=3, ge=1, le=10_000, description="Terms rarer than this are left out"
    )
    reported_terms: int = Field(
        default=40, ge=1, le=1000, description="Commonest terms kept in the result"
    )
    reported_journals: int = Field(
        default=25, ge=1, le=1000, description="Commonest journals kept in the result"
    )
    reported_authors: int = Field(
        default=25, ge=1, le=1000, description="Commonest authors kept in the result"
    )
    minimum_shared_authors: int = Field(
        default=2,
        ge=1,
        le=100,
        description="Records sharing at least this many authors belong to one co-authorship group. "
        "With one, a single common name joins unrelated teams.",
    )
    split_year: int | None = Field(
        default=None,
        description="Records from this year on count as recent; the median year by default",
    )
    extra_stop_words: list[str] = Field(
        default_factory=list, max_length=500, description="Words to leave out of the term counts"
    )
    include_bigrams: bool = Field(
        default=True, description="Count pairs of neighbouring words as terms too"
    )


class YearCount(BaseModel):
    year: int
    record_count: int


class NamedCount(BaseModel):
    name: str
    record_count: int
    first_year: int
    last_year: int


class TermCount(BaseModel):
    term: str
    record_count: int = Field(description="Records whose title or abstract contains the term")
    share: float
    earlier_share: float
    recent_share: float
    change: float = Field(description="Recent share minus earlier share, in percentage points")
    change_p_value: float | None = Field(
        default=None,
        description="Fisher's exact test of the term's counts before and against after the split",
    )
    change_q_value: float | None = Field(
        default=None, description="The same after correcting over every term counted"
    )


class SubjectCount(BaseModel):
    term: str
    record_count: int
    major_count: int = Field(
        description="Records where the indexer marked this as a main subject, not a mention"
    )
    share: float = Field(description="Share of the records that carry any indexing at all")


class TermLink(BaseModel):
    first: str
    second: str
    record_count: int = Field(description="Records whose title or abstract holds both terms")
    strength: float = Field(
        description="Jaccard index: records holding both over records holding either"
    )


class DuplicateGroup(BaseModel):
    reason: str
    records: list[str]


class CoauthorGroup(BaseModel):
    author_count: int
    record_count: int
    record_pairs: int = Field(
        default=0, description="Pairs of records among the group's members, all of them"
    )
    record_pairs_sharing_authors: int = Field(
        default=0,
        description=(
            "Pairs that share the required authors themselves. The rest are in the group because "
            "a path of shared authors runs between them, not because they have authors in common"
        ),
    )
    authors: list[str]


class LiteratureResult(BaseModel):
    record_count: int
    with_abstract: int
    earliest_year: int
    latest_year: int
    split_year: int
    recent_records: int
    sources: list[str]
    per_year: list[YearCount]
    journals: list[NamedCount]
    authors: list[NamedCount]
    terms: list[TermCount]
    rising_terms: list[TermCount]
    indexed_records: int = Field(
        default=0, description="Records carrying terms from a controlled vocabulary"
    )
    subjects: list[SubjectCount] = Field(
        default_factory=list, description="The commonest indexing terms, counted over those"
    )
    term_links: list[TermLink] = Field(
        default_factory=list,
        description=(
            "Pairs of the reported terms appearing in the same record, strongest first, up to "
            "a cap on both the terms considered and the pairs kept"
        ),
    )
    duplicates: list[DuplicateGroup] = Field(
        default_factory=list,
        description="Groups of records that look like the same work, up to a cap",
    )
    duplicate_group_count: int = Field(
        default=0, description="Groups of look-alike records found, before the reporting cap"
    )
    coauthor_groups: list[CoauthorGroup]
    coauthor_group_count: int
    largest_coauthor_group: int
    citations: list[str]
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
