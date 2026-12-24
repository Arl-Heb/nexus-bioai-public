"""Notes on a project or a run."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from nexus.core.database import Entity

BODY_LIMIT = 20_000
"""Characters a note may hold. A note is a paragraph of reasoning, not a document; anything
longer belongs in the report, which is generated from the results and cannot drift from them.
"""


class Note(Entity):
    __tablename__ = "notes"
    __table_args__ = (Index("ix_notes_project_run", "project_id", "run_id"),)

    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id"), index=True)
    # A note about one run, or about the project when there is none. The same table is read
    # both ways, because a project notebook is the notes of its runs plus the loose ones.
    run_id: Mapped[UUID | None] = mapped_column(ForeignKey("analysis_runs.id"))
    body: Mapped[str] = mapped_column(Text)
    # A figure key, not a picture. It gets redrawn from the run.
    pinned_figure: Mapped[str | None] = mapped_column(String(100))
    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.clock_timestamp(), onupdate=func.clock_timestamp()
    )


class NoteRevision(Entity):
    """The old wording, saved before each edit."""

    __tablename__ = "note_revisions"
    __table_args__ = (Index("ix_note_revisions_note", "note_id", "replaced_at"),)

    note_id: Mapped[UUID] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"), index=True)
    body: Mapped[str] = mapped_column(Text)
    pinned_figure: Mapped[str | None] = mapped_column(String(100))
    # When these words stopped being the note's. The note's own created_at says when they
    # started, for the first revision; for later ones the revision before it does.
    replaced_at: Mapped[datetime] = mapped_column(server_default=func.clock_timestamp())
