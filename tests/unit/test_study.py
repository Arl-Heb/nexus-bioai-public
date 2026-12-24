"""Writing several runs up as one document, without recalculating any of it."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from nexus.experiments.study import (
    NOTES_PER_RUN,
    SharedFinding,
    StudyNote,
    StudyRun,
    build_study_report,
)

WHEN = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)


def a_run(
    *,
    kind: str = "biomarker_discovery",
    dataset: str = "GSE23087 v1",
    status: str = "succeeded",
    report: str | None = "# Biomarker discovery\n\n## What was found\n\nThree features differ.\n",
    result: dict[str, object] | None = None,
    notes: tuple[StudyNote, ...] = (),
) -> StudyRun:
    return StudyRun(
        run_id=uuid4(),
        kind=kind,
        dataset=dataset,
        status=status,
        created_at=WHEN,
        result=result or {},
        report=report,
        notes=notes,
    )


def test_a_study_needs_runs() -> None:
    with pytest.raises(ValueError, match="made of runs"):
        build_study_report(title="Nothing", runs=[])


def test_each_report_sits_under_the_study_without_repeating_its_own_title() -> None:
    study = build_study_report(title="Smoking", runs=[a_run()], written_at=WHEN)
    assert study.startswith("# Smoking")
    # The run's own H1 becomes the section heading rather than a second line saying the same.
    assert "## Biomarker discovery — GSE23087 v1" in study
    assert "\n# Biomarker discovery" not in study
    # Its own sections are pushed down one level so they sit inside the study's.
    assert "### What was found" in study
    assert "\n## What was found" not in study


def test_a_hash_inside_a_fenced_block_is_not_a_heading() -> None:
    report = "# Methods\n\n```python\n# a comment, not a heading\nvalue = 1\n```\n"
    study = build_study_report(title="Code", runs=[a_run(report=report)])
    assert "# a comment, not a heading" in study
    assert "## a comment" not in study


def test_a_run_that_wrote_no_report_is_still_in_the_study() -> None:
    study = build_study_report(title="Partly", runs=[a_run(report=None, status="failed")])
    assert "This run wrote no report. Its status is failed." in study
    assert "some did not succeed" in study or "failed" in study


def test_what_no_run_corroborated_is_said_in_words() -> None:
    study = build_study_report(title="Alone", runs=[a_run(), a_run(kind="literature_profile")])
    assert "did not corroborate one another" in study


def test_what_the_runs_shared_names_each_run_and_what_it_said() -> None:
    first, second = a_run(), a_run(kind="literature_profile", dataset="pubmed-smoking v1")
    study = build_study_report(
        title="Shared",
        runs=[first, second],
        shared=[
            SharedFinding(
                label="CYP1B1",
                kind="gene",
                named_by=[
                    (first.run_id, first.kind, "differs between the groups"),
                    (second.run_id, second.kind, "rising in the literature"),
                ],
            )
        ],
        matched_on="identifier as the dataset carries it",
    )
    assert "CYP1B1" in study
    assert "differs between the groups" in study
    assert "rising in the literature" in study
    # What the match rests on is stated, because an exact match finds nothing across platforms.
    assert "identifier as the dataset carries it" in study


def test_every_limit_is_collected_once_with_who_said_it() -> None:
    shared_limit = "Not clinically validated."
    study = build_study_report(
        title="Limits",
        runs=[
            a_run(result={"limitations": [shared_limit], "warnings": ["90 samples is few."]}),
            a_run(kind="literature_profile", result={"limitations": [shared_limit]}),
        ],
    )
    assert study.count(shared_limit) == 1, "a limit two runs state is listed once"
    assert "biomarker_discovery, literature_profile" in study
    assert "90 samples is few." in study


def test_a_note_is_quoted_and_marked_as_a_persons_words() -> None:
    note = StudyNote(
        body="# My own heading\n\nThe second cohort is the one to believe.",
        written_at=WHEN,
        pinned_figure="feature_distributions",
    )
    study = build_study_report(title="Noted", runs=[a_run(notes=(note,))])
    assert "### Noted by hand, not by the engine" in study
    assert "> The second cohort is the one to believe." in study
    # A heading someone typed in the notebook is quoted, so it cannot break the study's outline.
    assert "> # My own heading" in study
    assert "\n# My own heading" not in study
    assert "written 2026-12-24" in study
    assert "about the feature distributions figure" in study


def test_a_long_notebook_is_pointed_at_rather_than_pasted_whole() -> None:
    notes = tuple(StudyNote(body=f"Note {index}") for index in range(NOTES_PER_RUN + 3))
    study = build_study_report(title="Many", runs=[a_run(notes=notes)])
    assert f"> Note {NOTES_PER_RUN - 1}" in study
    assert f"> Note {NOTES_PER_RUN}" not in study
    assert "3 further notes on this run are in the notebook." in study
