"""Reading lineages as the references write them, and summing a table to a rank."""

import numpy as np
import pandas as pd
import pytest

from nexus.datasets.taxonomy import RANKS, aggregate, group_name, parse_lineage

GREENGENES = (
    "k__Bacteria;p__Firmicutes;c__Bacilli;o__Lactobacillales;"
    "f__Lactobacillaceae;g__Lactobacillus;s__gasseri"
)
MGNIFY = (
    "sk__Bacteria;k__;p__Firmicutes;c__Bacilli;o__Lactobacillales;"
    "f__Lactobacillaceae;g__Lactobacillus"
)
SILVA = (
    "D_0__Bacteria;D_1__Firmicutes;D_2__Bacilli;D_3__Lactobacillales;"
    "D_4__Lactobacillaceae;D_5__Lactobacillus"
)


@pytest.mark.parametrize("name", [GREENGENES, MGNIFY, SILVA])
def test_the_three_reference_conventions_read_the_same(name: str) -> None:
    lineage = parse_lineage(name)
    assert lineage is not None
    assert lineage.at("domain") == "Bacteria"
    assert lineage.at("phylum") == "Firmicutes"
    assert lineage.at("genus") == "Lactobacillus"
    deepest = lineage.deepest()
    assert deepest is not None
    assert deepest[0] in {"genus", "species"}


def test_a_level_that_says_the_reference_could_not_place_it_is_no_name() -> None:
    lineage = parse_lineage("sk__Bacteria;p__Firmicutes;c__Clostridia;f__;g__uncultured")
    assert lineage is not None
    assert lineage.at("class") == "Clostridia"
    assert lineage.at("family") is None
    assert lineage.at("genus") is None
    assert lineage.deepest() == ("class", "Clostridia")


@pytest.mark.parametrize("name", ["OTU_1", "Lactobacillus", "", "a;b;c"])
def test_a_name_that_is_not_a_lineage_is_not_read_as_one(name: str) -> None:
    assert parse_lineage(name) is None


def test_an_unnamed_taxon_is_grouped_by_its_deepest_ancestor() -> None:
    patchy = parse_lineage("sk__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__")
    assert patchy is not None
    assert group_name(patchy, "genus") == "unplaced Lachnospiraceae (genus)"
    assert group_name(patchy, "family") == "Lachnospiraceae"
    bare = parse_lineage("sk__Bacteria;p__;c__")
    assert bare is not None
    assert group_name(bare, "genus") == "unplaced Bacteria (genus)"


def _table() -> pd.DataFrame:
    """Four taxa: two Lactobacillus, one unnamed Lachnospiraceae, one unnamed Firmicute."""
    columns = [
        "sk__Bacteria;p__Firmicutes;f__Lactobacillaceae;g__Lactobacillus;s__gasseri",
        "sk__Bacteria;p__Firmicutes;f__Lactobacillaceae;g__Lactobacillus;s__crispatus",
        "sk__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__",
        "sk__Bacteria;p__Firmicutes;f__;g__",
    ]
    return pd.DataFrame(
        np.array([[10, 20, 5, 1], [30, 40, 7, 2]]),
        index=pd.Index(["s1", "s2"], name="sample_id"),
        columns=columns,
    )


def test_a_table_summed_to_a_rank_keeps_every_read() -> None:
    summed = aggregate(_table(), "genus")
    assert summed.taxa_before == 4
    assert summed.taxa_after == 3
    assert summed.counts.to_numpy().sum() == _table().to_numpy().sum()
    assert list(summed.counts["Lactobacillus"]) == [30, 70]
    # The two unnamed taxa do not share an ancestor, so they are not summed together.
    assert sorted(summed.counts.columns) == [
        "Lactobacillus",
        "unplaced Firmicutes (genus)",
        "unplaced Lachnospiraceae (genus)",
    ]
    assert summed.unplaced_taxa == 2
    assert summed.unplaced_reads == 15
    assert summed.unplaced_groups == [
        "unplaced Firmicutes (genus)",
        "unplaced Lachnospiraceae (genus)",
    ]


def test_summing_to_a_higher_rank_puts_everything_in_one_place() -> None:
    summed = aggregate(_table(), "phylum")
    assert list(summed.counts.columns) == ["Firmicutes"]
    assert list(summed.counts["Firmicutes"]) == [36, 79]
    assert summed.unplaced_taxa == 0


def test_a_table_whose_names_are_not_lineages_is_refused() -> None:
    table = _table().rename(columns={_table().columns[0]: "OTU_1"})
    with pytest.raises(ValueError, match="not lineages"):
        aggregate(table, "genus")


def test_a_rank_that_is_not_one_is_refused() -> None:
    with pytest.raises(ValueError, match="not a rank"):
        aggregate(_table(), "subspecies")
    assert RANKS[0] == "domain"
