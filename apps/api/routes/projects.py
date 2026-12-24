from uuid import UUID

from fastapi import APIRouter

from apps.api.dependencies import Limit, Offset, Reader, SessionDependency, Writer
from apps.api.schemas import Page, ProjectCreate, ProjectRead
from nexus.accounts.service import grant_project
from nexus.projects import service

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", status_code=201)
def create_project(
    body: ProjectCreate, session: SessionDependency, principal: Writer
) -> ProjectRead:
    """Create a project. The key that creates it is granted access to it."""
    project = service.create_project(session, body.name, body.description)
    if not principal.is_admin:
        grant_project(session, principal.key, project.id)
        session.commit()
    return ProjectRead.model_validate(project)


@router.get("")
def list_projects(
    session: SessionDependency, principal: Reader, limit: Limit = 50, offset: Offset = 0
) -> Page[ProjectRead]:
    """List the projects this key reaches. An administrator's key sees all of them."""
    projects, total = service.list_projects(
        session, limit, offset, project_ids=principal.visible_projects()
    )
    return Page(items=[ProjectRead.model_validate(item) for item in projects], total=total)


@router.get("/{project_id}")
def get_project(project_id: UUID, session: SessionDependency, principal: Reader) -> ProjectRead:
    principal.require(project_id)
    return ProjectRead.model_validate(service.get_project(session, project_id))
