"""The report renderer: it must render our own reports and refuse to pass HTML through."""

from apps.dashboard.markup import headings, render, summarise


def test_headings_become_headings_one_level_down() -> None:
    # The page carries the <h1>, so a report's own title becomes an <h2>.
    assert "<h2>Biomarker discovery report</h2>" in render("# Biomarker discovery report")
    assert "<h3>Quality control</h3>" in render("## Quality control")


def test_a_table_becomes_a_table() -> None:
    html = render("| Model | AUROC |\n| --- | --- |\n| random_forest | 0.847 |")
    assert "<th>Model</th>" in html
    assert "<td>random_forest</td>" in html
    assert "---" not in html


def test_bullets_and_quotes() -> None:
    html = render("- first\n- second\n\n> **Research use only.** Not clinical.")
    assert html.count("<li>") == 2
    assert "<blockquote>" in html
    assert "<strong>Research use only.</strong>" in html


def test_html_in_a_report_is_shown_not_run() -> None:
    """Report text comes from datasets people upload, so a tag must never survive."""
    html = render("A sample called <script>alert(1)</script> was dropped")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_a_link_in_a_table_cell_cannot_be_javascript() -> None:
    html = render("[click](javascript:alert(1))")
    assert "javascript:" not in html.lower() or "<a" not in html


def test_escapes_written_by_the_report_helper_are_undone() -> None:
    # nexus.engines.reporting.escape backslash-escapes these before writing them.
    assert "AKR1C1|CYP1B1" in render(r"AKR1C1\|CYP1B1")
    assert "<strong>" not in render(r"\*\*not bold\*\*")


def test_a_code_span_keeps_its_contents() -> None:
    html = render("Set `**not bold**` in the config")
    assert "<code>**not bold**</code>" in html
    assert "<strong>" not in html


def test_a_pipe_inside_a_cell_does_not_split_it() -> None:
    html = render("| Feature | Note |\n| --- | --- |\n" + r"| GPX2 | a\|b |")
    assert html.count("<td>") == 2


def test_headings_are_listed_with_their_level() -> None:
    assert headings("# Title\n\n## Part\n\n### Detail") == [
        (1, "Title"),
        (2, "Part"),
        (3, "Detail"),
    ]


def test_the_summary_skips_the_banner_and_the_title() -> None:
    text = "# Report\n\n> **Research use only.**\n\nThe model found seven candidates."
    assert summarise(text) == "The model found seven candidates."


def test_an_empty_report_renders_to_nothing() -> None:
    assert render("") == ""
    assert summarise("") == ""
