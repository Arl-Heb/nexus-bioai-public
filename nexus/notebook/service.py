"""Notes. Functions that write also commit."""

from collections.abc import Collection, Sequence
from uuid import UUID

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from nexus.core.audit import record_event
from nexus.core.errors import InvalidInputError, NotFoundError
from nexus.experiments.models import AnalysisRun
from nexus.notebook.models import Note, NoteRevision
from nexus.projects.service import get_project


def create_note(
    session: Session,
    *,
    project_id: UUID,
    body: str,
    run_id: UUID | None = None,
    pinned_figure: str | None = None,
) -> Note:
    get_project(session, project_id)
    if run_id is not None:
        _run_in_project(session, run_id, project_id)
    elif pinned_figure:
        raise InvalidInputError(
            "A pinned figure belongs to a run, so name the run the figure is from.",
            [{"code": "figure_without_run"}],
        )
    note = Note(
        project_id=project_id, run_id=run_id, body=body, pinned_figure=pinned_figure or None
    )
    session.add(note)
    record_event(session, "note.created", note)
    session.commit()
    return note


def get_note(session: Session, note_id: UUID) -> Note:
    note = session.get(Note, note_id)
    if note is None:
        raise NotFoundError(f"Note {note_id} does not exist")
    return note


def list_notes(
    session: Session,
    *,
    limit: int,
    offset: int,
    project_id: UUID | None = None,
    run_id: UUID | None = None,
    project_notes_only: bool = False,
    project_ids: Collection[UUID] | None = None,
) -> tuple[Sequence[Note], int]:
    """One page, newest first, and the total.

    A project's notes include its runs' notes, unless `project_notes_only`. `project_ids` is what
    the key may see.
    """
    conditions: list[ColumnElement[bool]] = []
    if project_ids is not None:
        conditions.append(Note.project_id.in_(project_ids))
    if project_id is not None:
        conditions.append(Note.project_id == project_id)
    if run_id is not None:
        conditions.append(Note.run_id == run_id)
    elif project_notes_only:
        conditions.append(Note.run_id.is_(None))
    page = select(Note).where(*conditions).order_by(Note.created_at.desc(), Note.id)
    total = select(func.count()).select_from(Note).where(*conditions)
    return session.scalars(page.limit(limit).offset(offset)).all(), session.scalar(total) or 0


def edit_note(
    session: Session,
    note_id: UUID,
    *,
    body: str | None = None,
    pinned_figure: str | None = None,
    unpin: bool = False,
) -> Note:
    """Saves the old wording first. Moving a pin counts as an edit too."""
    note = get_note(session, note_id)
    session.add(NoteRevision(note_id=note.id, body=note.body, pinned_figure=note.pinned_figure))
    if body is not None:
        note.body = body
    if unpin:
        note.pinned_figure = None
    elif pinned_figure is not None:
        if note.run_id is None:
            raise InvalidInputError(
                "A pinned figure belongs to a run, and this note is about the project.",
                [{"code": "figure_without_run"}],
            )
        note.pinned_figure = pinned_figure
    record_event(session, "note.edited", note)
    session.commit()
    return note


def revisions_of(session: Session, note_id: UUID, *, limit: int = 100) -> Sequence[NoteRevision]:
    """Newest first."""
    get_note(session, note_id)
    found = session.execute(
        select(NoteRevision)
        .where(NoteRevision.note_id == note_id)
        .order_by(NoteRevision.replaced_at.desc(), NoteRevision.id.desc())
        .limit(limit)
    )
    return list(found.scalars())


def delete_note(session: Session, note_id: UUID) -> None:
    """Its revisions go too. The audit log keeps a record."""
    note = get_note(session, note_id)
    record_event(session, "note.deleted", note)
    session.delete(note)
    session.commit()


def _run_in_project(session: Session, run_id: UUID, project_id: UUID) -> AnalysisRun:
    """A note can't point at another project's run."""
    run = session.get(AnalysisRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} does not exist")
    if run.project_id != project_id:
        raise InvalidInputError(
            "That run belongs to another project, so a note in this one cannot be about it.",
            [{"code": "run_in_another_project"}],
        )
    return run
