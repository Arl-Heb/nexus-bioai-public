"""The naming step of the amplicon script, which decides what every read is called."""

from collections import Counter

from scripts.amplicon_table import RUN, V4, name_sequence

FAMILY = "sk__Bacteria;k__;p__P;c__C;o__O;f__F"


def test_a_near_match_is_named_to_genus_and_no_further() -> None:
    lineages = Counter({f"{FAMILY};g__G;s__one": 9, f"{FAMILY};g__G": 1})
    assert name_sequence(99.0, lineages) == f"{FAMILY};g__G"


def test_a_distant_match_is_named_only_as_far_as_its_identity_supports() -> None:
    lineages = Counter({f"{FAMILY};g__G": 10})
    assert name_sequence(90.0, lineages) == FAMILY
    assert name_sequence(76.0, lineages) == "sk__Bacteria;k__;p__P"
    assert name_sequence(60.0, lineages) == "Unassigned"


def test_matches_that_disagree_on_the_genus_stop_at_the_family() -> None:
    assert name_sequence(100.0, Counter({f"{FAMILY};g__G": 5, f"{FAMILY};g__H": 5})) == FAMILY


def test_references_without_a_genus_count_against_naming_one() -> None:
    assert name_sequence(100.0, Counter({f"{FAMILY};g__G": 5, f"{FAMILY};g__": 5})) == FAMILY


def test_the_region_between_the_primers_is_cut_out() -> None:
    region = "ACGT" * 63
    gene = "TTTT" + "GTGCCAGCAGCCGCGGTAA" + region + "ATTAGATACCCTGGTAGTCC" + "TTTT"
    found = V4.search(gene)
    assert found is not None
    assert found.group(1) == region


def test_only_a_run_accession_reaches_a_command() -> None:
    assert RUN.match("SRR7533819")
    assert not RUN.match("SRR7533819/../x")
    assert not RUN.match("--help")
