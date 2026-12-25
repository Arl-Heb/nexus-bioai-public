"""Report helpers and the groupings the engines share."""

import numpy as np
import pytest

from nexus.engines.clustering import average_linkage, butina, single_linkage
from nexus.engines.reporting import escape, many, number, reproducibility_section


def test_untrusted_text_cannot_add_html_links_or_table_cells() -> None:
    hostile = "<script>x</script> | [a](http://evil) `code`\n# heading"
    escaped = escape(hostile)
    assert "\n" not in escaped
    for character in "<|[`":
        assert escaped.count(character) == escaped.count("\\" + character)


def test_numbers() -> None:
    assert number(None) == "n/a"
    assert number(0.0) == "0.000"
    assert number(0.12345) == "0.123"
    assert number(1.5e-9) == "1.50e-09"


def test_a_count_of_one_is_not_written_as_a_plural() -> None:
    assert many(1, "term") == "1 term"
    assert many(0, "term") == "0 terms"
    assert many(2, "term") == "2 terms"
    assert many(1, "analysis", "analyses") == "1 analysis"
    assert many(3, "analysis", "analyses") == "3 analyses"


def test_a_setting_that_holds_nothing_says_so() -> None:
    """An empty list rendered to nothing, so the line stopped at the colon."""
    lines = reproducibility_section(
        {
            "run_id": "r1",
            "code": {"version": "0.1.0", "git_commit": "abc", "uncommitted_changes": False},
            "environment": {"python": "3.12", "platform": "linux", "packages": {"numpy": "2"}},
            "dataset": {"files": []},
            "config": {"covariates": [], "depth": 0, "seed": 7, "column": None, "names": ["a"]},
        }
    )
    written = dict(
        line.removeprefix("- `").split("`: ", 1) for line in lines if line.startswith("- `")
    )
    assert written["covariates"] == "none"
    assert written["column"] == "none"
    # Zero is a setting, not an absence.
    assert written["depth"] == "0"
    assert written["seed"] == "7"
    assert written["names"] == "a"


def test_single_linkage_joins_chains_of_links_and_keeps_lone_names() -> None:
    groups = single_linkage([("a", "b"), ("b", "c"), ("e", "f")], ["a", "b", "c", "d", "e", "f"])
    assert groups == [["a", "b", "c"], ["e", "f"], ["d"]]


def test_single_linkage_includes_names_that_only_appear_in_a_link() -> None:
    assert single_linkage([("a", "b")]) == [["a", "b"]]


def test_butina_does_not_join_a_chain_into_one_cluster() -> None:
    """a-b-c is one cluster under single linkage, because b links the two ends."""
    links = [("a", "b"), ("b", "c"), ("e", "f")]
    names = ["a", "b", "c", "d", "e", "f"]
    assert single_linkage(links, names) == [["a", "b", "c"], ["e", "f"], ["d"]]
    assert butina(links, names) == [["b", "a", "c"], ["e", "f"], ["d"]]


def test_butina_starts_from_the_most_connected_name() -> None:
    links = [("a", "b"), ("a", "c"), ("a", "d"), ("e", "f")]
    groups = butina(links, ["a", "b", "c", "d", "e", "f"])
    assert groups[0] == ["a", "b", "c", "d"]
    assert groups[1] == ["e", "f"]


def test_butina_leaves_an_unlinked_name_alone_and_takes_names_from_links() -> None:
    assert butina([], ["a", "b"]) == [["a"], ["b"]]
    assert butina([("a", "b")]) == [["a", "b"]]


def test_butina_assigns_every_name_exactly_once() -> None:
    links = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "a")]
    groups = butina(links, ["a", "b", "c", "d", "e"])
    flat = [name for group in groups for name in group]
    assert sorted(flat) == ["a", "b", "c", "d", "e"]
    assert len(flat) == len(set(flat))


def test_a_tree_joins_the_closest_pair_first_and_keeps_the_distances() -> None:
    """Two tight pairs, far from each other: the tree must say so, not just group them."""
    distances = np.array(
        [
            [0.0, 0.1, 0.9, 0.9],
            [0.1, 0.0, 0.9, 0.9],
            [0.9, 0.9, 0.0, 0.2],
            [0.9, 0.9, 0.2, 0.0],
        ]
    )
    tree = average_linkage(distances, ["a", "b", "c", "d"], 0.5)
    assert [(merge.left, merge.right) for merge in tree.merges] == [
        ("a", "b"),
        ("c", "d"),
        ("@0", "@1"),
    ]
    assert [merge.distance for merge in tree.merges] == pytest.approx([0.1, 0.2, 0.9])
    assert tree.groups == (("a", "b"), ("c", "d"))


def test_where_a_tree_is_cut_decides_the_groups() -> None:
    distances = np.array(
        [
            [0.0, 0.1, 0.9, 0.9],
            [0.1, 0.0, 0.9, 0.9],
            [0.9, 0.9, 0.0, 0.2],
            [0.9, 0.9, 0.2, 0.0],
        ]
    )
    names = ["a", "b", "c", "d"]
    assert average_linkage(distances, names, 0.95).groups == (("a", "b", "c", "d"),)
    assert average_linkage(distances, names, 0.15).groups == (("a", "b"), ("c",), ("d",))
    assert average_linkage(distances, names, 0.05).groups == (("a",), ("b",), ("c",), ("d",))


def test_the_newick_branches_add_up_to_the_distance_between_two_leaves() -> None:
    """A reader of a tree expects the path between two leaves to be their distance."""
    distances = np.array([[0.0, 0.4, 0.8], [0.4, 0.0, 0.8], [0.8, 0.8, 0.0]])
    newick = average_linkage(distances, ["a", "b", "c"], 0.5).newick()
    assert newick.endswith(";")
    # a and b join at 0.4, so each sits 0.2 below the node; c joins the pair at 0.8.
    assert "a:0.2000" in newick
    assert "b:0.2000" in newick
    assert "c:0.4000" in newick


def test_a_tree_over_one_compound_is_that_compound() -> None:
    tree = average_linkage(np.zeros((1, 1)), ["only"], 0.5)
    assert tree.groups == (("only",),)
    assert tree.merges == ()
    assert tree.newick() == ";"
