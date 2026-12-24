"""Figure colours, and the maths to check they stay apart.

The tests run them through three kinds of colour blindness (Viénot, Brettel and Mollon 1999) and
greyscale.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

# These differ in lightness as well as hue, so they survive colour blindness and greyscale. The
# first set didn't.
ACCENT = "#0e6f68"
CONTRAST = "#d08b14"
MUTED = "#c5cad1"
# Same lightness as the accent, so it isn't safe in greyscale. Screen only (see KNOWN_ISSUES).
ALERT = "#a33a10"
# Reference marks: the chance line, a threshold, a limit. Dark enough to read on white and on the
# dark page, and never used to tell one category from another.
GUIDE = "#6b7280"
INK = "#333333"
CATEGORIES = (ACCENT, CONTRAST, MUTED)
# Okabe and Ito's eight colours. Closer together than the three above, so the tests use a lower
# bar.
MANY = (
    "#0072b2",
    "#d55e00",
    "#009e73",
    "#cc79a7",
    "#e69f00",
    "#56b4e9",
    "#f0e442",
    "#333333",
)
# Two colours this far apart in L*a*b* are told apart at a glance; under about 10 they are not.
MINIMUM_SEPARATION = 20.0
# A greyscale ratio of 1.5 is the least that survives a printer.
MINIMUM_GREYSCALE_RATIO = 1.5
# Two colours under about 10 units apart are read as one. The eight-colour set is held to that
# line rather than to the 20 above, and its closest pair under a deficiency is 10.9.
MANY_MINIMUM_SEPARATION = 10.0

# sRGB to LMS, and the three deficiency projections within LMS, from Viénot et al. (1999).
_TO_LMS = np.array(
    [
        [0.31399022, 0.63951294, 0.04649755],
        [0.15537241, 0.75789446, 0.08670142],
        [0.01775239, 0.10944209, 0.87256922],
    ]
)
_FROM_LMS = np.linalg.inv(_TO_LMS)
_DEFICIENCIES = {
    "protanopia": np.array([[0.0, 1.05118294, -0.05116099], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "deuteranopia": np.array([[1.0, 0.0, 0.0], [0.9513092, 0.0, 0.04866992], [0.0, 0.0, 1.0]]),
    "tritanopia": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.86744736, 1.86727089, 0.0]]),
}
DEFICIENCIES = tuple(_DEFICIENCIES)


def _channels(colour: str) -> NDArray[np.float64]:
    value = colour.lstrip("#")
    return np.array([int(value[at : at + 2], 16) / 255 for at in (0, 2, 4)])


def _linear(channels: NDArray[np.float64]) -> NDArray[np.float64]:
    """Undo the sRGB transfer curve."""
    return np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)


def _encoded(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    bright = 1.055 * np.clip(linear, 0, None) ** (1 / 2.4) - 0.055
    return np.clip(np.where(linear <= 0.0031308, linear * 12.92, bright), 0, 1)


def simulate(colour: str, deficiency: str) -> str:
    """How a colour looks with one kind of colour blindness."""
    linear = _linear(_channels(colour))
    reduced = _FROM_LMS @ (_DEFICIENCIES[deficiency] @ (_TO_LMS @ linear))
    channels = (_encoded(reduced) * 255).round().astype(int)
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def luminance(colour: str) -> float:
    """Relative luminance: how it prints in grey."""
    return float(np.dot(_linear(_channels(colour)), [0.2126, 0.7152, 0.0722]))


def contrast_ratio(first: str, second: str) -> float:
    """WCAG ratio, 1 to 21."""
    light, dark = sorted([luminance(first), luminance(second)], reverse=True)
    return (light + 0.05) / (dark + 0.05)


def separation(first: str, second: str) -> float:
    """CIE76 distance in L*a*b*. Under about 10 looks like the same colour."""
    return float(np.linalg.norm(_lab(first) - _lab(second)))


def _lab(colour: str) -> NDArray[np.float64]:
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    white = np.array([0.95047, 1.0, 1.08883])
    ratios = (matrix @ _linear(_channels(colour))) / white
    adjusted: Any = np.where(ratios > 0.008856, np.cbrt(ratios), 7.787 * ratios + 16 / 116)
    return np.array(
        [
            116 * adjusted[1] - 16,
            500 * (adjusted[0] - adjusted[1]),
            200 * (adjusted[1] - adjusted[2]),
        ]
    )
