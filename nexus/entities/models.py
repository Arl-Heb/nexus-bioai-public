from uuid import UUID

from sqlalchemy import ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from nexus.core.database import Entity


class RunEntity(Entity):
    """One thing one run named. There's no master entity table, so no run's label has to win."""

    __tablename__ = "run_entities"
    __table_args__ = (
        # Reading a run's entities, and finding every run that named one.
        Index("ix_run_entities_run", "run_id"),
        Index("ix_run_entities_lookup", "kind", "entity_id"),
    )

    run_id: Mapped[UUID] = mapped_column(ForeignKey("analysis_runs.id"), index=True)
    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    entity_id: Mapped[str] = mapped_column(String(300))
    label: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(200))
    rank: Mapped[int]
    matched_on: Mapped[str] = mapped_column(String(100))
    """What a link to this row rests on. Every row says it, so a looser match added later is
    told apart from an identifier that agreed exactly."""
