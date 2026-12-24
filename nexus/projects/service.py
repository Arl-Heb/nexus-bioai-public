"""Projects. Functions that write also commit."""

from collections.abc import Collection, Sequence
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from nexus.core.audit import record_event
from nexus.core.errors import NotFoundError
from nexus.projects.models import Project


def create_project(session: Session, name: str, description: str = "") -> Project:
    project = Project(name=name, description=description)
    session.add(project)
    record_event(session, "project.created", project)
    session.commit()
    return project


def get_project(session: Session, project_id: UUID) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise NotFoundError(f"Project {project_id} does not exist")
    return project


def list_projects(
    session: Session,
    limit: int,
    offset: int,
    project_ids: Collection[UUID] | None = None,
) -> tuple[Sequence[Project], int]:
    """One page, newest first, and the total. `project_ids=None` means all of them."""
    page = select(Project).order_by(Project.created_at.desc(), Project.id)
    total = select(func.count()).select_from(Project)
    if project_ids is not None:
        page = page.where(Project.id.in_(project_ids))
        total = total.where(Project.id.in_(project_ids))
    projects = session.scalars(page.limit(limit).offset(offset)).all()
    return projects, session.scalar(total) or 0
