"""Placing a graph's nodes: what the spring layout must get right to be worth drawing."""

import math

import pytest

from nexus.figures.layout import MAX_NODES, spring_layout


def distance(places: dict[str, tuple[float, float]], first: str, second: str) -> float:
    return math.dist(places[first], places[second])


def test_two_joined_groups_come_out_as_two_clumps() -> None:
    edges = [
        ("a", "b", 1.0),
        ("b", "c", 1.0),
        ("a", "c", 1.0),
        ("x", "y", 1.0),
        ("y", "z", 1.0),
        ("x", "z", 1.0),
    ]
    places = spring_layout(["a", "b", "c", "x", "y", "z"], edges, seed=1)
    within = [distance(places, *pair) for pair in (("a", "b"), ("b", "c"), ("x", "y"))]
    between = [distance(places, one, two) for one in "abc" for two in "xyz"]
    assert min(between) > 3 * max(within)


def test_the_same_graph_lands_in_the_same_place_twice() -> None:
    """A figure that moves between two runs of one analysis cannot be compared with itself."""
    edges = [("a", "b", 0.8), ("b", "c", 0.4)]
    assert spring_layout(["a", "b", "c"], edges, seed=3) == spring_layout(
        ["a", "b", "c"], edges, seed=3
    )
    assert spring_layout(["a", "b", "c"], edges, seed=4) != spring_layout(
        ["a", "b", "c"], edges, seed=3
    )


def test_every_node_lands_on_the_unit_square() -> None:
    edges = [("a", "b", 1.0), ("c", "d", 0.5), ("d", "e", 0.5)]
    places = spring_layout(["a", "b", "c", "d", "e", "lonely"], edges, seed=2)
    assert set(places) == {"a", "b", "c", "d", "e", "lonely"}
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in places.values())


def test_a_heavier_edge_pulls_harder() -> None:
    edges = [("a", "b", 1.0), ("c", "d", 0.1)]
    places = spring_layout(["a", "b", "c", "d"], edges, seed=5)
    assert distance(places, "a", "b") < distance(places, "c", "d")


def test_nothing_and_too_much_are_both_refused_plainly() -> None:
    assert spring_layout([], []) == {}
    assert spring_layout(["only"], []) == {"only": (0.5, 0.5)}
    with pytest.raises(ValueError, match="more than this layout draws"):
        spring_layout([str(index) for index in range(MAX_NODES + 1)], [])
