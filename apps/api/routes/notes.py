from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from apps.api.dependencies import Limit, Offset, Reader, SessionDependency, Writer
from apps.api.schemas import NoteCreate, NoteRead, NoteRevisionRead, NoteUpdate, Page
from nexus.notebook import service

router = APIRouter(prefix="/notes", tags=["notes"])


@router.post("", status_code=201)
def create_note(body: NoteCreate, session: SessionDependency, principal: Writer) -> NoteRead:
    """Write a note about a project, or about one of the runs inside it."""
    principal.require(body.project_id)
    note = service.create_note(
        session,
        project_id=body.project_id,
        run_id=body.run_id,
        body=body.body,
        pinned_figure=body.pinned_figure,
    )
    return NoteRead.model_validate(note)


@router.get("")
def list_notes(
    session: SessionDependency,
    principal: Reader,
    project_id: Annotated[UUID | None, Query(description="Only this project's notes")] = None,
    run_id: Annotated[UUID | None, Query(description="Only the notes about this run")] = None,
    project_notes_only: Annotated[
        bool, Query(description="Leave out the notes about a run, keeping the project's own")
    ] = False,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[NoteRead]:
    """Notes in the projects this key reaches, newest first.

    A project's notes include its runs' notes, because the notebook is the project's
    reasoning; `project_notes_only` narrows that to the ones not about any run.
    """
    if project_id is not None:
        principal.require(project_id)
    notes, total = service.list_notes(
        session,
        project_id=project_id,
        run_id=run_id,
        project_notes_only=project_notes_only,
        limit=limit,
        offset=offset,
        project_ids=principal.visible_projects(),
    )
    return Page(items=[NoteRead.model_validate(note) for note in notes], total=total)


@router.get("/{note_id}/revisions")
def note_revisions(
    note_id: UUID, session: SessionDependency, principal: Reader, limit: Limit = 50
) -> Page[NoteRevisionRead]:
    """What this note said before, newest replacement first.

    An edit keeps the words it replaced, so a reader can see how a reading changed rather than
    only where it ended up. The note's current words are not in here; they are the note.
    """
    note = service.get_note(session, note_id)
    principal.require(note.project_id)
    revisions = service.revisions_of(session, note_id, limit=limit)
    return Page(
        items=[NoteRevisionRead.model_validate(revision) for revision in revisions],
        total=len(revisions),
    )


@router.get("/{note_id}")
def read_note(note_id: UUID, session: SessionDependency, principal: Reader) -> NoteRead:
    note = service.get_note(session, note_id)
    principal.require(note.project_id)
    return NoteRead.model_validate(note)


@router.patch("/{note_id}")
def edit_note(
    note_id: UUID, body: NoteUpdate, session: SessionDependency, principal: Writer
) -> NoteRead:
    """Change a note's words, or what it is pinned to. Send `unpin` to pin it to nothing."""
    note = service.get_note(session, note_id)
    principal.require(note.project_id)
    edited = service.edit_note(
        session,
        note_id,
        body=body.body,
        pinned_figure=body.pinned_figure,
        unpin=body.unpin,
    )
    return NoteRead.model_validate(edited)


@router.delete("/{note_id}", status_code=204)
def delete_note(note_id: UUID, session: SessionDependency, principal: Writer) -> None:
    note = service.get_note(session, note_id)
    principal.require(note.project_id)
    service.delete_note(session, note_id)
