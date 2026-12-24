"""Spring layout (Fruchterman-Reingold), since Vega-Lite doesn't have one.

Same seed, same picture. Only the links mean anything, not the distances.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
_ITERATIONS = 300
# Above this the picture is a hairball and the layout is slow; callers trim before asking.
MAX_NODES = 600


def spring_layout(
    names: Sequence[str],
    edges: Sequence[tuple[str, str, float]],
    seed: int = 0,
    iterations: int = _ITERATIONS,
) -> dict[str, tuple[float, float]]:
    """Positions on the unit square. Heavier edges (0 to 1) pull harder."""
    if not names:
        return {}
    if len(names) > MAX_NODES:
        raise ValueError(f"{len(names)} nodes is more than this layout draws ({MAX_NODES})")
    index = {name: position for position, name in enumerate(names)}
    count = len(names)
    generator = np.random.default_rng(seed)
    points = generator.random((count, 2))
    if count == 1:
        return {names[0]: (0.5, 0.5)}
    pairs = np.array(
        [(index[first], index[second]) for first, second, _ in edges if first != second],
        dtype=np.intp,
    ).reshape(-1, 2)
    weights = np.array([weight for first, second, weight in edges if first != second], dtype=float)
    # The distance at which repulsion and attraction balance on an even grid.
    optimal = float(np.sqrt(1.0 / count))
    step = 0.1
    for _ in range(iterations):
        difference = points[:, None, :] - points[None, :, :]
        distance = np.sqrt((difference**2).sum(axis=2))
        np.fill_diagonal(distance, np.inf)
        push = (difference / distance[:, :, None] ** 2) * optimal**2
        movement = push.sum(axis=1)
        if pairs.size:
            along = points[pairs[:, 0]] - points[pairs[:, 1]]
            length = np.sqrt((along**2).sum(axis=1))
            length = np.where(length > 1e-9, length, 1e-9)
            pull = (along / length[:, None]) * (length**2 / optimal)[:, None]
            pull *= weights[:, None]
            np.add.at(movement, pairs[:, 0], -pull)
            np.add.at(movement, pairs[:, 1], pull)
        size = np.sqrt((movement**2).sum(axis=1))
        size = np.where(size > 1e-9, size, 1e-9)
        points += (movement / size[:, None]) * np.minimum(size, step)[:, None]
        step *= 0.98
    lowest, highest = points.min(axis=0), points.max(axis=0)
    span = np.where(highest - lowest > 1e-9, highest - lowest, 1.0)
    points = (points - lowest) / span
    return {name: (float(points[row, 0]), float(points[row, 1])) for name, row in index.items()}
