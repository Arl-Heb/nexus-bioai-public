"""Focus and noise measures, Otsu + watershed segmentation, object shapes. No trained model
involved.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import gaussian, laplace, threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import disk, remove_small_holes, remove_small_objects, white_tophat
from skimage.segmentation import clear_border, watershed


@dataclass(frozen=True)
class Quality:
    """Measured on the image before segmentation."""

    mean_intensity: float
    intensity_spread: float
    focus: float
    saturated_fraction: float
    signal_to_noise: float | None


def focus_score(plane: NDArray[np.float64]) -> float:
    """Variance of the Laplacian; lower is blurrier. Noise raises it too."""
    return float(np.var(laplace(plane)))


def signal_to_noise(plane: NDArray[np.float64], foreground: NDArray[np.bool_]) -> float | None:
    """(object mean - background mean) / background SD, or nothing where there is no such ratio.

    A plane with no foreground or no background has no signal to compare, and a background with no
    spread at all has nothing to divide by. Through a registered dataset neither can happen — the
    loader refuses an image whose pixels are all one value, and a segmentation always leaves some
    of both on an image that is not — but `measure-large-image` reads a file straight off disk, so
    the cases are reachable there. None, not nan: a nan does not survive being stored.
    """
    background = ~foreground
    if not foreground.any() or not background.any():
        return None
    values = plane[background]
    spread = float(values.std())
    average = float(values.mean())
    # An even background does not come out at exactly zero spread: the standard deviation of
    # identical floats lands around 5e-17, which divided into a real difference gave 1e16 and
    # passed an `== 0.0` guard straight through. The machine's own epsilon is the yardstick.
    if spread <= np.finfo(np.float64).eps * max(1.0, abs(average)):
        return None
    return float((plane[foreground].mean() - average) / spread)


def measure_quality(plane: NDArray[np.float64], foreground: NDArray[np.bool_]) -> Quality:
    top = float(plane.max())
    return Quality(
        mean_intensity=float(plane.mean()),
        intensity_spread=float(plane.std()),
        focus=focus_score(plane),
        saturated_fraction=float((plane >= top - 1e-6).mean()) if top >= 1.0 - 1e-6 else 0.0,
        signal_to_noise=signal_to_noise(plane, foreground),
    )


def flatten_background(plane: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """White top hat, to remove uneven background. The radius must be bigger than the objects."""
    return np.asarray(white_tophat(plane, footprint=disk(radius)), dtype=float)


def segment(
    plane: NDArray[np.float64],
    *,
    smoothing: float,
    minimum_pixels: int,
    exclude_border: bool,
    split_touching: bool,
    threshold: float | None = None,
) -> tuple[NDArray[np.int32], float]:
    """Label the bright objects, and return the threshold used.

    Otsu unless `threshold` is given, which is how tiles share the whole image's cut.
    """
    smoothed = gaussian(plane, sigma=smoothing) if smoothing else plane
    if threshold is None:
        threshold = float(threshold_otsu(smoothed))
    foreground = smoothed > threshold
    if minimum_pixels > 1:
        # These remove what is smaller than or equal to max_size, so subtract one.
        foreground = remove_small_holes(foreground, max_size=minimum_pixels - 1)
        foreground = remove_small_objects(foreground, max_size=minimum_pixels - 1)
    if exclude_border:
        foreground = clear_border(foreground)
    labels = np.asarray(ndimage.label(foreground)[0], dtype=np.int32)
    if split_touching and labels.max():
        labels = _split(foreground, minimum_pixels)
    return labels, threshold


def _split(foreground: NDArray[np.bool_], minimum_pixels: int) -> NDArray[np.int32]:
    """Split touching objects: watershed on the distance transform."""
    distance = np.asarray(ndimage.distance_transform_edt(foreground), dtype=float)
    # A separation of at least the radius of the smallest object keeps one seed per object.
    distance_between = max(int(np.sqrt(minimum_pixels / np.pi)), 1)
    peaks = peak_local_max(
        distance, labels=foreground, min_distance=distance_between, exclude_border=False
    )
    seeds = np.zeros(foreground.shape, dtype=np.int32)
    for index, (row, column) in enumerate(peaks, start=1):
        seeds[row, column] = index
    if not peaks.size:
        return np.asarray(ndimage.label(foreground)[0], dtype=np.int32)
    return np.asarray(watershed(-distance, seeds, mask=foreground), dtype=np.int32)


@dataclass(frozen=True)
class Object:
    """Lengths are in pixels."""

    label: int
    area: float
    equivalent_diameter: float
    perimeter: float
    eccentricity: float
    solidity: float
    mean_intensity: float
    centroid_row: float
    centroid_column: float
    channel_means: tuple[float, ...] = ()
    """Mean intensity inside the object in each channel of the image, in channel order.
    Empty for a greyscale image, whose only intensity is ``mean_intensity``."""


def describe_objects(
    labels: NDArray[np.int32],
    plane: NDArray[np.float64],
    limit: int,
    channels: Sequence[NDArray[np.float64]] = (),
) -> list[Object]:
    """Shape and intensity per object, largest first.

    Shapes come from `labels` and brightness from `plane`, so you can segment on one channel and
    measure another.
    """
    stacked = np.stack([plane, *channels], axis=-1) if channels else plane
    regions = sorted(regionprops(labels, intensity_image=stacked), key=lambda item: -item.area)
    return [
        Object(
            channel_means=tuple(float(value) for value in np.atleast_1d(region.intensity_mean)[1:]),
            label=int(region.label),
            area=float(region.area),
            equivalent_diameter=float(region.equivalent_diameter_area),
            perimeter=float(region.perimeter),
            eccentricity=float(region.eccentricity),
            solidity=float(region.solidity),
            mean_intensity=float(np.atleast_1d(region.intensity_mean)[0]),
            centroid_row=float(region.centroid[0]),
            centroid_column=float(region.centroid[1]),
        )
        for region in regions[:limit]
    ]


def dice(first: NDArray[np.bool_], second: NDArray[np.bool_]) -> float:
    """2 * overlap / (area a + area b)."""
    total = int(first.sum()) + int(second.sum())
    if total == 0:
        return 1.0
    return float(2 * int((first & second).sum()) / total)


def summarise(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(values) > 1 else 0.0
