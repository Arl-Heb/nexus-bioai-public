"""Counting words, so a sentence agrees with the number in front of it."""

from collections.abc import Iterable, Sequence
from difflib import get_close_matches


def many(count: int, thing: str, plural: str = "") -> str:
    """So a report does not say "1 terms"."""
    return f"{count} {thing if count == 1 else (plural or thing + 's')}"


def agree(count: int, singular: str, plural: str) -> str:
    """The verb form that goes with a count, so a warning does not say "1 samples have"."""
    return singular if count == 1 else plural


def no_such_column(
    wanted: str | Sequence[str],
    available: Iterable[str],
    *,
    where: str = "metadata",
    purpose: str = "",
) -> str:
    """A reader who misspelled a column name needs to see the ones that are there."""
    asked = [wanted] if isinstance(wanted, str) else list(wanted)
    columns = [str(name) for name in available]
    close = get_close_matches(asked[0], columns, n=3, cutoff=0.6) if len(asked) == 1 else []
    did_you = f" Did you mean {', '.join(repr(name) for name in close)}?" if close else ""
    missing = ", ".join(repr(name) for name in asked)
    head = (
        f"The {where} has no {'column' if len(asked) == 1 else 'columns'} {missing}"
        f"{' ' + purpose if purpose else ''}"
    )
    if not columns:
        return f"{head}, and no columns at all.{did_you}"
    shown = sorted(columns)[:12]
    rest = "" if len(columns) <= 12 else f", and {len(columns) - 12} more"
    return f"{head}.{did_you} It has: {', '.join(shown)}{rest}."
