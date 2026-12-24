"""Finding text in pixels: what it catches, what it misses, and what it makes up."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from nexus.datasets.burnin import look_for_text

FONT_PATHS = (
    "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
WRITTEN = ("DOE^JANE 1954-03-02", "MRN 88120345", "ACME HOSPITAL CT", "17/04/2021 09:32")


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    pytest.skip("no TrueType font on this machine to draw an overlay with")


def scan(seed: int, size: int = 512) -> NDArray[np.float64]:
    """A picture with structure but no writing: blobs, speckle and a dark surround."""
    generator = np.random.default_rng(seed)
    base = ndimage.gaussian_filter(generator.normal(0.5, 0.3, (size, size)), 6)
    base += ndimage.gaussian_filter(generator.normal(0, 1.0, (size, size)), 1.5) * 0.15
    rows, columns = np.mgrid[0:size, 0:size]
    base[((rows - size / 2) ** 2 + (columns - size / 2) ** 2) >= (size * 0.45) ** 2] = 0.02
    for _ in range(300):
        row, column = generator.integers(0, size, 2)
        base[row : row + generator.integers(1, 4), column : column + generator.integers(1, 4)] = 1.0
    return np.asarray(np.clip(base, 0, 1), dtype=float)


def written_on(
    plane: NDArray[np.float64], text: str, size: int = 18, corner: str = "tl", fill: int = 255
) -> NDArray[np.float64]:
    picture = Image.fromarray((plane * 255).astype(np.uint8))
    width, height = picture.size
    spot = {
        "tl": (8, 8),
        "tr": (width - 220, 8),
        "bl": (8, height - 32),
        "br": (width - 220, height - 32),
    }[corner]
    ImageDraw.Draw(picture).text(spot, text, fill=fill, font=_font(size))
    return np.asarray(np.asarray(picture, dtype=float) / 255.0, dtype=float)


def test_an_overlay_at_the_usual_size_is_found_wherever_it_sits() -> None:
    """Measured: 40 of 40, in every corner, at 18 pixels."""
    corners = ("tl", "tr", "bl", "br")
    found = sum(
        look_for_text(written_on(scan(seed), WRITTEN[seed % 4], corner=corners[seed % 4])).found
        for seed in range(40)
    )
    assert found == 40


def test_nothing_is_claimed_in_a_picture_with_no_writing_on_it() -> None:
    """Measured: 0 of 40, on pictures that carry blobs, speckle and a bright rim."""
    assert sum(look_for_text(scan(seed)).found for seed in range(40)) == 0


@pytest.mark.parametrize(
    ("size", "least"),
    [(18, 20), (24, 20), (36, 20)],
)
def test_text_from_eighteen_pixels_up_is_found_every_time(size: int, least: int) -> None:
    found = sum(
        look_for_text(written_on(scan(seed), WRITTEN[seed % 4], size=size)).found
        for seed in range(20)
    )
    assert found >= least


def test_small_text_is_missed_and_that_is_known() -> None:
    """Found 6 of 20 at 12 px, 10 of 20 at 14, none at 10 or below. No hit doesn't mean no text."""
    at_fourteen = sum(
        look_for_text(written_on(scan(seed), WRITTEN[seed % 4], size=14)).found
        for seed in range(20)
    )
    at_ten = sum(
        look_for_text(written_on(scan(seed), WRITTEN[seed % 4], size=10)).found
        for seed in range(20)
    )
    assert 5 <= at_fourteen <= 16
    assert at_ten <= 2


def test_dark_writing_on_a_bright_field_is_found_too() -> None:
    """An ultrasound export writes black on white as readily as the other way round."""
    found = sum(
        look_for_text(written_on(np.clip(1 - scan(seed), 0, 1), WRITTEN[seed % 4], fill=0)).found
        for seed in range(20)
    )
    assert found == 20


def test_rows_of_round_objects_are_not_writing() -> None:
    """The case the rule exists to survive: a picture of many similar objects in rows."""
    generator = np.random.default_rng(1)
    rows, columns = np.mgrid[0:256, 0:256]
    scattered = np.zeros((256, 256))
    for _ in range(60):
        row, column = generator.integers(10, 246, 2)
        scattered[(rows - row) ** 2 + (columns - column) ** 2 <= 9] = 1.0
    assert not look_for_text(scattered).found

    # A regular grid is the worst case: aligned, evenly spaced, all of one size.
    grid = np.zeros((256, 256))
    for row in range(20, 240, 30):
        for column in range(20, 240, 14):
            grid[row : row + 9, column : column + 6] = 1.0
    assert not look_for_text(grid).found
    assert not look_for_text(generator.normal(0.5, 0.2, (512, 512))).found


def test_a_flat_or_empty_image_is_answered_rather_than_refused() -> None:
    assert not look_for_text(np.zeros((64, 64))).found
    assert not look_for_text(np.array([])).found
    assert not look_for_text(np.zeros((4, 4, 3))).found


def test_the_line_says_where_it_is() -> None:
    found = look_for_text(written_on(scan(2), "MRN 88120345", corner="br"))
    assert found.found
    assert found.describe(512, 512).endswith("bottom right")
    top_left = look_for_text(written_on(scan(2), "MRN 88120345", corner="tl"))
    assert "top left" in top_left.describe(512, 512)
