"""Turn our reports into HTML.

Not a general Markdown library, because those let raw HTML through and report text comes from
uploaded data. Everything is escaped first.
"""

import re
from collections.abc import Iterable, Sequence
from html import escape

_ESCAPED = re.compile(r"\\([\\`*_\[\]|<>&~])")
_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_PLACEHOLDER = "\x00{}\x00"


def _inline(text: str) -> str:
    """Escape first. Code spans come out before emphasis, so a * inside code stays a *."""
    spans: list[str] = []

    def keep(match: re.Match[str]) -> str:
        spans.append(match.group(1))
        return _PLACEHOLDER.format(len(spans) - 1)

    text = _CODE.sub(keep, escape(text, quote=False))
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    text = _LINK.sub(r'<a href="\2" rel="noreferrer noopener">\1</a>', text)
    for index, span in enumerate(spans):
        # The span is already escaped: it was taken from the escaped text.
        text = text.replace(_PLACEHOLDER.format(index), f"<code>{_ESCAPED.sub(r'\1', span)}</code>")
    return _ESCAPED.sub(r"\1", text)


def _cells(line: str) -> list[str]:
    """Split a table row, leaving escaped pipes alone."""
    parts = re.split(r"(?<!\\)\|", line.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [part.strip() for part in parts]


def _is_divider(line: str) -> bool:
    cells = _cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells)


def _table(lines: Sequence[str]) -> list[str]:
    header, *body = lines
    out = ['<div class="table-scroll"><table>', "<thead><tr>"]
    out.extend(f"<th>{_inline(cell)}</th>" for cell in _cells(header))
    out.extend(["</tr></thead>", "<tbody>"])
    for row in body:
        out.append("<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in _cells(row)) + "</tr>")
    out.append("</tbody></table></div>")
    return out


def render(text: str) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    paragraph: list[str] = []
    bullets: list[str] = []
    quote: list[str] = []
    table_rows: list[str] = []

    def flush() -> None:
        nonlocal paragraph, bullets, quote, table_rows
        if paragraph:
            out.append("<p>" + "<br>".join(_inline(line) for line in paragraph) + "</p>")
            paragraph = []
        if bullets:
            out.append("<ul>" + "".join(f"<li>{_inline(item)}</li>" for item in bullets) + "</ul>")
            bullets = []
        if quote:
            out.append(
                "<blockquote>"
                + "".join(f"<p>{_inline(line)}</p>" for line in quote)
                + "</blockquote>"
            )
            quote = []
        if table_rows:
            out.extend(_table(table_rows))
            table_rows = []

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        heading = re.fullmatch(r"(#{1,6})\s+(.*)", stripped)
        if heading:
            flush()
            level = min(6, len(heading.group(1)) + 1)  # The page already carries an <h1>.
            out.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            continue
        if stripped.startswith("|"):
            if _is_divider(stripped):
                continue
            if not table_rows and (paragraph or bullets or quote):
                flush()
            table_rows.append(stripped)
            continue
        if table_rows:
            flush()
        if stripped.startswith("> "):
            if paragraph or bullets:
                flush()
            quote.append(stripped[2:])
            continue
        bullet = re.fullmatch(r"[-*]\s+(.*)", stripped)
        if bullet:
            if paragraph or quote:
                flush()
            bullets.append(bullet.group(1))
            continue
        if bullets or quote:
            flush()
        paragraph.append(stripped)
    flush()
    return "\n".join(out)


def headings(text: str) -> list[tuple[int, str]]:
    """For the contents list."""
    found: list[tuple[int, str]] = []
    for raw in text.split("\n"):
        heading = re.fullmatch(r"(#{1,6})\s+(.*)", raw.strip())
        if heading:
            found.append((len(heading.group(1)), _ESCAPED.sub(r"\1", heading.group(2))))
    return found


def summarise(text: str, limit: int = 240) -> str:
    """First real paragraph, skipping the banner."""
    for block in _blocks(text.split("\n")):
        if block.startswith(("#", ">", "|", "-")):
            continue
        return block[:limit] + ("..." if len(block) > limit else "")
    return ""


def _blocks(lines: Iterable[str]) -> Iterable[str]:
    current: list[str] = []
    for raw in lines:
        if raw.strip():
            current.append(raw.strip())
        elif current:
            yield " ".join(current)
            current = []
    if current:
        yield " ".join(current)
