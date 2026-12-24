"""Ordering rows so that a heatmap's axis groups what belongs together."""

from itertools import pairwise

import numpy as np

from nexus.engines.clustering import clustered_order


def test_two_blocks_of_similar_rows_come_out_as_two_runs() -> None:
    rows = np.array(
        [
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.1, 1.0, 0.9],
            [1.0, 0.9, 0.1, 0.0],
            [0.1, 0.0, 0.9, 1.0],
        ]
    )
    order = clustered_order(rows, ["a", "b", "c", "d", "e"])
    assert sorted(order) == ["a", "b", "c", "d", "e"]
    first = {"a", "c", "e"}
    # Every member of a block sits beside another member: two runs, not five.
    runs = sum(1 for one, two in pairwise(order) if (one in first) != (two in first))
    assert runs == 1


def test_an_order_is_stable_and_short_inputs_are_left_alone() -> None:
    rows = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1]])
    assert clustered_order(rows, ["a", "b", "c", "d"]) == clustered_order(
        rows, ["a", "b", "c", "d"]
    )
    assert clustered_order(rows[:2], ["a", "b"]) == ["a", "b"]
    assert clustered_order(np.array([[1.0]]), ["a"]) == ["a"]


def test_rows_that_rise_together_cluster_by_correlation_not_by_level() -> None:
    """A heatmap of expression groups features by their pattern, whatever their loudness."""
    rows = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [3.0, 2.0, 1.0], [30.0, 20.0, 10.0]])
    order = clustered_order(rows, ["up", "up_loud", "down", "down_loud"], metric="correlation")
    rising = {"up", "up_loud"}
    runs = sum(1 for one, two in pairwise(order) if (one in rising) != (two in rising))
    assert runs == 1
