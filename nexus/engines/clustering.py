"""Clustering shared by the sequence, structure and compound engines."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def pairs_within(group: Sequence[str]) -> list[tuple[str, str]]:
    """Every pair of a cluster's members, each sorted, so a cluster can be asked how much of it was
    linked rather than how it was reached.
    """
    return [
        (first, second) if first <= second else (second, first)
        for index, first in enumerate(group)
        for second in group[index + 1 :]
    ]


class ClusterLinkage(BaseModel):
    """How much of one cluster met the rule it was formed by."""

    members: int
    pairs: int = Field(description="Pairs among the members, all of them")
    pairs_linked: int = Field(
        description=(
            "Pairs that met the rule themselves. Single linkage only needs a path through the "
            "group, so this can be far short of every pair"
        )
    )


def single_linkage(edges: Iterable[tuple[str, str]], names: Iterable[str] = ()) -> list[list[str]]:
    """Connected components, largest first. Everything in `names` is returned, even if nothing links
    it.
    """
    parent: dict[str, str] = {name: name for name in names}

    def root(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for first, second in edges:
        parent[root(first)] = root(second)
    groups: dict[str, list[str]] = {}
    for name in sorted(parent):
        groups.setdefault(root(name), []).append(name)
    return sorted(groups.values(), key=lambda group: (-len(group), group))


def butina(edges: Iterable[tuple[str, str]], names: Iterable[str] = ()) -> list[list[str]]:
    """Taylor-Butina: the best-connected name takes its free neighbours, then repeat.

    Unlike single linkage it can't chain, because every member is a neighbour of its cluster's
    centre.
    """
    linked: dict[str, set[str]] = {name: set() for name in names}
    for first, second in edges:
        linked.setdefault(first, set()).add(second)
        linked.setdefault(second, set()).add(first)
    order = sorted(linked, key=lambda name: (-len(linked[name]), name))
    assigned: set[str] = set()
    groups: list[list[str]] = []
    for centre in order:
        if centre in assigned:
            continue
        members = [centre, *sorted(linked[centre] - assigned - {centre})]
        assigned.update(members)
        groups.append(members)
    return sorted(groups, key=lambda group: (-len(group), group))


@dataclass(frozen=True)
class Merge:
    left: str
    right: str
    distance: float
    size: int


@dataclass(frozen=True)
class Hierarchy:
    merges: tuple[Merge, ...]
    groups: tuple[tuple[str, ...], ...]
    height: float
    """The distance the tree was cut at to give those groups."""

    def newick(self) -> str:
        """Newick, for phylogenetics viewers. Nodes sit at half the merge distance so leaf-to-leaf
        paths add up.
        """
        subtrees: dict[str, str] = {}
        heights: dict[str, float] = {}
        for index, merge in enumerate(self.merges):
            name = f"@{index}"
            height = merge.distance / 2.0
            parts = []
            for child in (merge.left, merge.right):
                below = heights.get(child, 0.0)
                parts.append(f"{subtrees.pop(child, child)}:{height - below:.4f}")
            subtrees[name] = "(" + ",".join(parts) + ")"
            heights[name] = height
        return ",".join(sorted(subtrees.values())) + ";"


def average_linkage(
    distances: NDArray[np.float64], names: Sequence[str], height: float
) -> Hierarchy:
    """Average-linkage tree over a square distance matrix, cut at `height`."""
    if len(names) < 2:
        return Hierarchy((), tuple((name,) for name in names), height)
    condensed = squareform(np.asarray(distances, dtype=float), checks=False)
    tree = linkage(condensed, method="average")
    labels: dict[int, str] = dict(enumerate(names))
    sizes: dict[int, int] = dict.fromkeys(range(len(names)), 1)
    merges = []
    for index, (left, right, distance, size) in enumerate(tree):
        node = len(names) + index
        labels[node] = f"@{index}"
        sizes[node] = int(size)
        merges.append(
            Merge(
                left=labels[int(left)],
                right=labels[int(right)],
                distance=float(distance),
                size=int(size),
            )
        )
    assignments = fcluster(tree, t=height, criterion="distance")
    grouped: dict[int, list[str]] = {}
    for name, cluster in zip(names, assignments, strict=True):
        grouped.setdefault(int(cluster), []).append(name)
    groups = tuple(
        tuple(sorted(members))
        for members in sorted(grouped.values(), key=lambda members: (-len(members), members))
    )
    return Hierarchy(tuple(merges), groups, height)


def clustered_order(
    values: NDArray[np.float64], names: Sequence[str], metric: str = "euclidean"
) -> list[str]:
    """Leaf order for a heatmap, so similar rows sit together."""
    if len(names) < 3:
        return list(names)
    tree = linkage(np.asarray(values, dtype=float), method="average", metric=metric)
    ordered = optimal_leaf_ordering(tree, np.asarray(values, dtype=float), metric=metric)
    return [names[index] for index in leaves_list(ordered)]
