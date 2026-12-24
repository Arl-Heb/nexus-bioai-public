"""The figures' colours, measured rather than asserted."""

from itertools import combinations

import pytest

from nexus.figures.palette import (
    ACCENT,
    ALERT,
    CATEGORIES,
    CONTRAST,
    DEFICIENCIES,
    GUIDE,
    MINIMUM_GREYSCALE_RATIO,
    MINIMUM_SEPARATION,
    MUTED,
    contrast_ratio,
    luminance,
    separation,
    simulate,
)

DARK_PAGE = "#111111"
LIGHT_PAGE = "#ffffff"


def test_the_category_colours_stay_apart_under_every_deficiency() -> None:
    for first, second in combinations(CATEGORIES, 2):
        assert separation(first, second) > MINIMUM_SEPARATION
        for deficiency in DEFICIENCIES:
            apart = separation(simulate(first, deficiency), simulate(second, deficiency))
            assert apart > MINIMUM_SEPARATION, f"{first} and {second} collapse under {deficiency}"


def test_the_category_colours_survive_a_greyscale_printer() -> None:
    for first, second in combinations(CATEGORIES, 2):
        assert contrast_ratio(first, second) > MINIMUM_GREYSCALE_RATIO


def test_the_fourth_colour_separates_by_hue_but_not_in_grey() -> None:
    """Recorded, not hidden: this is why a four-category figure is a figure for a screen."""
    for colour in CATEGORIES:
        for deficiency in DEFICIENCIES:
            assert separation(simulate(ALERT, deficiency), simulate(colour, deficiency)) > 20
    assert contrast_ratio(ALERT, ACCENT) < MINIMUM_GREYSCALE_RATIO


def test_every_mark_reads_on_a_light_page_and_on_a_dark_one() -> None:
    # 3:1 is the WCAG bar for a graphical mark, as against 4.5:1 for body text.
    for colour in (ACCENT, CONTRAST, MUTED, ALERT, GUIDE):
        assert max(contrast_ratio(colour, LIGHT_PAGE), contrast_ratio(colour, DARK_PAGE)) > 3.0
    for colour in (ACCENT, GUIDE, ALERT):
        assert contrast_ratio(colour, LIGHT_PAGE) > 3.0, "the saved figure is drawn on white"


def test_a_reference_line_is_never_a_category_colour() -> None:
    assert GUIDE not in CATEGORIES
    assert all(separation(GUIDE, colour) > MINIMUM_SEPARATION for colour in (ACCENT, CONTRAST))


def test_the_simulation_leaves_grey_alone_and_moves_a_red() -> None:
    """A check on the arithmetic itself: grey has no hue to lose, a red loses a great deal."""
    grey = "#808080"
    for deficiency in DEFICIENCIES:
        assert separation(grey, simulate(grey, deficiency)) < 2
    assert separation("#d00000", simulate("#d00000", "protanopia")) > 20


def test_luminance_runs_from_black_to_white() -> None:
    assert luminance("#000000") == pytest.approx(0.0)
    assert luminance(LIGHT_PAGE) == pytest.approx(1.0)
    assert contrast_ratio("#000000", LIGHT_PAGE) == pytest.approx(21.0)


def test_the_eight_colour_set_holds_apart_under_every_deficiency() -> None:
    """Eight cannot be as far apart as three, so they are held to the lower bar and measured."""
    from nexus.figures.palette import MANY, MANY_MINIMUM_SEPARATION

    assert len(set(MANY)) == 8
    for first, second in combinations(MANY, 2):
        for deficiency in DEFICIENCIES:
            apart = separation(simulate(first, deficiency), simulate(second, deficiency))
            assert apart > MANY_MINIMUM_SEPARATION, f"{first} and {second} under {deficiency}"
