"""Counting, checked by hand. All the records are made up."""

from pathlib import Path

import pytest

from nexus.datasets.records import LiteratureRecord, check_records
from nexus.engines.base import EngineInputs
from nexus.engines.literature.analysis import (
    STOP_WORDS,
    coauthor_groups,
    coauthorships,
    duplicate_groups,
    median_year,
    shares,
    term_counts,
    term_links,
    tokenise,
)
from nexus.engines.literature.engine import LiteratureEngine
from nexus.engines.literature.schemas import LiteratureConfig, LiteratureResult
from tests.unit.test_records import manifest

pytestmark = pytest.mark.scientific


def record(
    identifier: str,
    year: int,
    title: str,
    abstract: str = "",
    authors: tuple[str, ...] = (),
    doi: str = "",
    journal: str = "A Journal",
    full_names: tuple[str, ...] = (),
    orcids: tuple[str, ...] = (),
) -> LiteratureRecord:
    return LiteratureRecord(
        record_id=identifier,
        title=title,
        source="fixture",
        year=year,
        journal=journal,
        authors=authors,
        author_full_names=full_names,
        author_orcids=orcids,
        doi=doi,
        abstract=abstract,
    )


def test_tokenising_drops_stop_words_and_short_words() -> None:
    words = tokenise("The biomarker of a Study was in the blood", STOP_WORDS)
    assert words == ["biomarker", "blood"]
    # Hyphens and apostrophes stay inside a word.
    assert tokenise("single-cell crohn's disease", STOP_WORDS) == [
        "single-cell",
        "crohn's",
        "disease",
    ]


def test_a_term_is_counted_once_per_record() -> None:
    records = [
        record("1", 2020, "Biomarker biomarker biomarker", "biomarker again"),
        record("2", 2021, "Something else"),
    ]
    counts = term_counts(records, bigrams=False)
    assert counts["biomarker"] == 1
    assert counts["something"] == 1


def test_a_word_pair_is_not_invented_across_the_title_and_the_abstract() -> None:
    counts = term_counts([record("1", 2020, "ending word", "starting word")])
    assert "ending starting" not in counts
    assert counts["ending word"] == 1
    assert counts["starting word"] == 1


def test_bigrams_are_counted_when_asked_for() -> None:
    records = [record("1", 2020, "single cell sequencing")]
    with_pairs = term_counts(records)
    without = term_counts(records, bigrams=False)
    assert with_pairs["single cell"] == 1
    assert "single cell" not in without
    assert with_pairs["single"] == without["single"] == 1


def test_shares_are_the_fraction_of_records_containing_a_term() -> None:
    records = [
        record("1", 2020, "Biomarker work"),
        record("2", 2021, "Biomarker work"),
        record("3", 2022, "Imaging work"),
    ]
    found = shares(records, ["biomarker", "imaging", "absent"], bigrams=False)
    assert found["biomarker"] == pytest.approx(2 / 3)
    assert found["imaging"] == pytest.approx(1 / 3)
    assert found["absent"] == 0.0
    assert shares([], ["biomarker"]) == {"biomarker": 0.0}


def test_the_median_year_splits_the_records() -> None:
    records = [record(str(index), 2000 + index, "A title") for index in range(5)]
    assert median_year(records) == 2002
    assert sum(1 for item in records if item.year >= 2002) == 3


def test_duplicates_are_found_by_doi_and_by_title() -> None:
    records = [
        record("1", 2020, "A shared title", doi="10.1/x"),
        record("2", 2021, "a shared title!", doi="10.1/X"),
        record("3", 2021, "A different title", doi="10.1/y"),
        record("4", 2022, "A different title"),
    ]
    groups = duplicate_groups(records)
    assert ("the same DOI", ["1", "2"]) in groups
    # Records 3 and 4 share a title but not a DOI, and the pair is reported once.
    assert ("the same title", ["3", "4"]) in groups
    assert len(groups) == 2


def test_a_group_is_a_team_that_published_together_more_than_once() -> None:
    records = [
        record("1", 2020, "One", authors=("Able A", "Baker B", "Clark C")),
        record("2", 2021, "Two", authors=("Able A", "Baker B")),
        record("3", 2021, "Three", authors=("Davis D", "Evans E")),
    ]
    assert coauthor_groups(records, 2) == [(2, ["Able A", "Baker B", "Clark C"])]


def test_one_common_name_does_not_join_two_teams() -> None:
    records = [
        record("1", 2020, "One", authors=("Able A", "Wang Y")),
        record("2", 2020, "Two", authors=("Able A", "Wang Y")),
        record("3", 2020, "Three", authors=("Baker B", "Wang Y")),
        record("4", 2020, "Four", authors=("Baker B", "Wang Y")),
    ]
    assert coauthor_groups(records, 2) == [(2, ["Able A", "Wang Y"]), (2, ["Baker B", "Wang Y"])]
    # What the default guards against.
    assert [size for size, _ in coauthor_groups(records, 1)] == [4]


def test_full_names_tell_apart_people_who_share_initials() -> None:
    initials = ("Wang Y", "Zhang L")
    records = [
        record("1", 2020, "One", authors=initials, full_names=("Wang, Yan", "Zhang, Li")),
        record("2", 2020, "Two", authors=initials, full_names=("Wang, Yifan", "Zhang, Lei")),
    ]
    assert coauthor_groups(records, 2) == []
    assert records[0].people == ("Wang, Yan", "Zhang, Li")


def test_an_orcid_separates_two_people_of_one_name_and_joins_one_spelled_two_ways() -> None:
    """The case names cannot do either way round."""
    shared = ("Wang, Yan", "Zhang, Li")
    namesakes = [
        record("1", 2020, "One", full_names=shared, orcids=("0000-0002-1825-0097", "")),
        record("2", 2020, "Two", full_names=shared, orcids=("0000-0002-1825-0098", "")),
    ]
    # One shared name is not enough to join them, and the Wangs are now two people.
    assert coauthor_groups(namesakes, 2) == []
    assert namesakes[0].people == ("orcid:0000-0002-1825-0097", "Zhang, Li")

    one_person = [
        record(
            "1",
            2020,
            "One",
            full_names=("Wang, Yan", "Able, A"),
            orcids=("0000-0002-1825-0097", ""),
        ),
        record(
            "2",
            2020,
            "Two",
            full_names=("Wang, Y-Y", "Able, A"),
            orcids=("0000-0002-1825-0097", ""),
        ),
    ]
    assert [size for size, _ in coauthor_groups(one_person, 2)] == [2]


def test_an_author_slot_without_an_orcid_still_matches_by_name() -> None:
    records = [
        record("1", 2020, "One", full_names=("Able, Alice", "Baker, Ben"), orcids=("", "")),
        record("2", 2020, "Two", full_names=("Able, Alice", "Baker, Ben")),
    ]
    assert [size for size, _ in coauthor_groups(records, 2)] == [2]
    assert records[0].people == ("Able, Alice", "Baker, Ben")


def corpus() -> list[dict[str, str | int]]:
    """A fabricated corpus with a known answer: 'imaging' rises, 'array' falls."""
    rows = []
    for index in range(10):
        year = 2015 + index // 5  # five records in 2015, five in 2016
        early = index < 5
        rows.append(
            {
                "record_id": f"F{index:03d}",
                "title": "Array based marker discovery" if early else "Imaging based discovery",
                "source": "fixture",
                "year": year,
                "journal": "First Journal" if early else "Second Journal",
                "authors": "Able A; Baker B" if early else "Clark C",
                "doi": f"10.0000/fixture.{index}",
                "abstract": "A fabricated abstract for testing.",
                "keywords": "",
                "url": "",
            }
        )
    return rows


def written(tmp_path: Path) -> dict[str, Path]:
    import pandas as pd

    path = tmp_path / "x.csv"
    pd.DataFrame(corpus()).to_csv(path, index=False, lineterminator="\n")
    return {"x.csv": path}


def test_the_fixture_corpus_validates(tmp_path: Path) -> None:
    check = check_records(manifest(), written(tmp_path))
    assert check.errors == []
    assert check.data is not None
    assert len(check.data) == 10


def test_the_engine_counts_what_the_corpus_contains(tmp_path: Path) -> None:
    result = LiteratureEngine().run(
        LiteratureConfig(minimum_term_count=2),
        EngineInputs(manifest=manifest(), files=written(tmp_path)),
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    assert parsed.record_count == 10
    assert (parsed.earliest_year, parsed.latest_year) == (2015, 2016)
    assert [(item.year, item.record_count) for item in parsed.per_year] == [(2015, 5), (2016, 5)]
    assert parsed.split_year == 2016
    assert parsed.recent_records == 5
    journals = {item.name: item.record_count for item in parsed.journals}
    assert journals == {"First Journal": 5, "Second Journal": 5}
    authors = {item.name: item.record_count for item in parsed.authors}
    assert authors == {"Able A": 5, "Baker B": 5, "Clark C": 5}
    # Able and Baker always publish together; Clark never with them.
    assert [(group.record_count, group.authors) for group in parsed.coauthor_groups] == [
        (5, ["Able A", "Baker B"])
    ]
    assert parsed.coauthor_group_count == 1
    assert any("by initials only" in warning for warning in parsed.warnings)
    assert parsed.largest_coauthor_group == 2


def test_a_group_too_large_to_be_one_team_is_flagged(tmp_path: Path) -> None:
    import pandas as pd

    rows = [{**corpus()[0], "record_id": f"G{index}", "doi": ""} for index in range(100)]
    path = tmp_path / "x.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    whole = manifest().model_copy(
        update={"study": manifest().study.model_copy(update={"sample_count": 100})}
    )
    result = LiteratureEngine().run(
        LiteratureConfig(), EngineInputs(manifest=whole, files={"x.csv": path})
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    assert any("probably several teams" in warning for warning in parsed.warnings)
    # Every record here is a copy of one record, so every pair shares its authors: a complete
    # graph, not a chain. The warning gives both numbers rather than assuming which it is.
    assert any("4950 of its 4950 record pairs" in warning for warning in parsed.warnings)
    (group,) = parsed.coauthor_groups
    assert (group.record_pairs, group.record_pairs_sharing_authors) == (4950, 4950)


def test_the_planted_change_in_terms_is_found(tmp_path: Path) -> None:
    result = LiteratureEngine().run(
        LiteratureConfig(minimum_term_count=2),
        EngineInputs(manifest=manifest(), files=written(tmp_path)),
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    terms = {item.term: item for item in parsed.terms}
    assert terms["imaging"].earlier_share == 0.0
    assert terms["imaging"].recent_share == 1.0
    assert terms["array"].recent_share == 0.0
    rising = [item.term for item in parsed.rising_terms]
    assert "imaging" in rising
    assert "array" not in rising
    # A term in every record cannot rise.
    assert terms["discovery"].change == 0.0


def test_citations_are_built_from_the_records_only(tmp_path: Path) -> None:
    result = LiteratureEngine().run(
        LiteratureConfig(), EngineInputs(manifest=manifest(), files=written(tmp_path))
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    assert len(parsed.citations) == 10
    for citation, row in zip(
        parsed.citations, sorted(corpus(), key=lambda r: -int(str(r["year"]))), strict=True
    ):
        assert str(row["title"]) in citation
        assert f"fixture:{row['record_id']}" in citation
        assert str(row["doi"]) in citation


def test_term_links_count_the_records_two_terms_share() -> None:
    """Hand-computable: four records, two terms planted together and one apart."""
    records = [
        record("1", 2020, "hypoxia and tumour growth", "hypoxia drives tumour growth"),
        record("2", 2021, "tumour hypoxia revisited", "hypoxia in the tumour"),
        record("3", 2021, "hypoxia alone", "hypoxia without the other word"),
        record("4", 2022, "tumour alone", "tumour without the other word"),
        record("5", 2022, "hypoxia and tumour again", "both words appear here"),
    ]
    links = term_links(records, ["hypoxia", "tumour"], minimum_records=1, minimum_strength=0.0)
    assert len(links) == 1
    first, second, both, strength = links[0]
    assert {first, second} == {"hypoxia", "tumour"}
    assert both == 3, "records 1, 2 and 5 hold both"
    assert strength == pytest.approx(3 / 5), "five records hold either"


def test_a_phrase_is_never_linked_to_its_own_words() -> None:
    records = [
        record(str(index), 2020, "lung cancer screening", "lung cancer is screened")
        for index in range(5)
    ]
    links = term_links(
        records,
        ["lung", "cancer", "lung cancer", "screening"],
        minimum_records=1,
        minimum_strength=0.0,
    )
    joined = {frozenset((first, second)) for first, second, _, _ in links}
    assert frozenset(("lung", "lung cancer")) not in joined
    assert frozenset(("cancer", "lung cancer")) not in joined
    # The pairs that share no word are kept, and here every record holds all of them.
    assert frozenset(("lung", "cancer")) in joined
    assert frozenset(("lung cancer", "screening")) in joined


def test_a_pair_below_either_threshold_is_dropped() -> None:
    records = [
        record("1", 2020, "hypoxia and tumour", "both"),
        *[record(str(index), 2021, "hypoxia only", "one") for index in range(2, 12)],
    ]
    assert term_links(records, ["hypoxia", "tumour"], minimum_records=2) == []
    weak = term_links(records, ["hypoxia", "tumour"], minimum_records=1, minimum_strength=0.5)
    assert weak == [], "one record in eleven is a tenth of them, not a link"


def test_subjects_are_counted_over_the_records_a_person_indexed(tmp_path: Path) -> None:
    """A record indexing has not reached carries no terms, so it is not in the denominator."""
    import pandas as pd

    rows = corpus()
    # Six of the ten records are indexed; the 2016 ones mostly are not, as indexing lags.
    for index, row in enumerate(rows):
        if index < 6:
            row["mesh_terms"] = "Shared Subject; Early Subject"
            row["mesh_major_terms"] = "Early Subject" if index < 3 else ""
    path = tmp_path / "x.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")

    result = LiteratureEngine().run(
        LiteratureConfig(minimum_term_count=2),
        EngineInputs(manifest=manifest(), files={"x.csv": path}),
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    assert parsed.indexed_records == 6
    counts = {item.term: item for item in parsed.subjects}
    assert set(counts) == {"Shared Subject", "Early Subject"}
    assert counts["Shared Subject"].record_count == 6
    # The share is of the six indexed records, not of the ten in the corpus.
    assert counts["Shared Subject"].share == pytest.approx(1.0)
    assert counts["Shared Subject"].major_count == 0
    assert counts["Early Subject"].major_count == 3
    assert any("carry no indexing terms" in warning for warning in parsed.warnings)

    report = LiteratureEngine().render_report(
        result.result.model_dump(),
        manifest(),
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": [{"name": "x.csv", "sha256": "a" * 64}]},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
            "config": {},
        },
    )
    assert "## Subjects a person assigned" in report
    assert "6 of 10 records carry terms from a controlled vocabulary" in report
    assert "Main subject" in report


def test_a_corpus_with_no_indexing_says_nothing_about_subjects(tmp_path: Path) -> None:
    result = LiteratureEngine().run(
        LiteratureConfig(minimum_term_count=2),
        EngineInputs(manifest=manifest(), files=written(tmp_path)),
    )
    parsed = LiteratureResult.model_validate(result.result.model_dump())
    assert parsed.indexed_records == 0
    assert parsed.subjects == []
    assert not any("indexing" in warning for warning in parsed.warnings)


def test_the_report_says_how_much_of_the_corpus_an_orcid_covers(tmp_path: Path) -> None:
    import pandas as pd

    rows = corpus()
    for index, row in enumerate(rows[:3]):
        row["author_orcids"] = "0000-0002-1825-0097; " if index < 2 else "0000-0002-1825-0098; "
    path = tmp_path / "x.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    output = LiteratureEngine().run(
        LiteratureConfig(), EngineInputs(manifest(), {"x.csv": path}, n_jobs=1)
    )
    result = LiteratureResult.model_validate(output.result.model_dump())
    assert any(
        "3 of 10 records carry at least one ORCID, covering 3 of" in warning
        for warning in result.warnings
    )
    report = LiteratureEngine().render_report(
        output.result.model_dump(),
        manifest(),
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": [{"name": "x.csv", "sha256": "a" * 64}]},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
            "config": {},
        },
    )
    assert "carry at least one ORCID" in report


_VOCABULARY = [
    "imaging",
    "sequencing",
    "cohort",
    "biomarker",
    "pathway",
    "mutation",
    "expression",
    "resistance",
    "screening",
    "tumour",
    "receptor",
    "inflammation",
    "microbiome",
    "variant",
    "antibody",
    "metabolism",
    "signalling",
    "culture",
    "recurrence",
    "survival",
]


def _drifting_corpus(size: int, seed: int, lift: float) -> list[dict[str, object]]:
    """Years drawn independently of the words, so no term truly rises, unless `lift` plants one."""
    import numpy as np

    generator = np.random.default_rng([size, seed, int(lift * 100)])
    shares = np.linspace(0.08, 0.5, len(_VOCABULARY))
    rows: list[dict[str, object]] = []
    for index in range(size):
        year = int(generator.integers(2010, 2026))
        words = [
            word
            for word, share in zip(_VOCABULARY, shares, strict=True)
            if generator.random() < share
        ]
        if lift and year >= 2018 and generator.random() < lift:
            words.append("transformer")
        rows.append(
            {
                "record_id": f"D{index:04d}",
                "title": " ".join(words) or "untitled study",
                "source": "fixture",
                "year": year,
                "journal": "First Journal",
                "authors": "Able A",
                "doi": f"10.0000/drift.{index}",
                "abstract": "",
                "keywords": "",
                "url": "",
            }
        )
    return rows


def _rising_in(tmp_path: Path, size: int, seed: int, lift: float) -> list[str]:
    import pandas as pd

    path = tmp_path / f"{size}-{seed}-{lift}.csv"
    pd.DataFrame(_drifting_corpus(size, seed, lift)).to_csv(path, index=False, lineterminator="\n")
    whole = manifest().model_copy(
        update={"study": manifest().study.model_copy(update={"sample_count": size})}
    )
    output = LiteratureEngine().run(
        LiteratureConfig(), EngineInputs(manifest=whole, files={"x.csv": path})
    )
    parsed = LiteratureResult.model_validate(output.result.model_dump())
    return [item.term for item in parsed.rising_terms]


def test_a_small_corpus_does_not_call_most_of_its_terms_rising(tmp_path: Path) -> None:
    """Sixty records, nothing planted: the five-point threshold alone called 17 terms of 20."""
    called = [len(_rising_in(tmp_path, 60, seed, 0.0)) for seed in range(6)]
    assert sum(called) <= 2, called


def test_a_term_that_really_does_rise_is_still_reported(tmp_path: Path) -> None:
    for seed in range(3):
        assert "transformer" in _rising_in(tmp_path, 120, seed, 0.8)


def test_a_chain_of_teams_says_how_few_of_its_pairs_share_authors() -> None:
    # Each record shares two authors with the next and none with the one after, so single linkage
    # joins all six. Measured on a 40-record corpus drawing five authors each from a pool of
    # sixty: one group of 30 to 35 records with 37 to 44 of its 435 to 595 pairs sharing authors.
    records = [
        record(
            f"r{index}",
            2020,
            f"Paper {index}",
            authors=(f"Author {index}A", f"Author {index}B", f"Author {index + 1}A",
                     f"Author {index + 1}B"),
        )
        for index in range(6)
    ]  # fmt: skip
    (group,) = coauthorships(records, 2)
    assert len(group.members) == 6
    assert (group.pairs, group.pairs_linked) == (15, 5)
