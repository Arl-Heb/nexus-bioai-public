"""Managing API keys. Every endpoint here needs an administrator's key."""

from uuid import UUID

from fastapi import APIRouter

from apps.api.dependencies import Administrator, SessionDependency
from apps.api.schemas import ApiKeyCreate, ApiKeyCreated, ApiKeyRead
from nexus.accounts import service

router = APIRouter(prefix="/api-keys", tags=["api keys"])


@router.post("", status_code=201)
def create_key(
    body: ApiKeyCreate, session: SessionDependency, principal: Administrator
) -> ApiKeyCreated:
    """Create a key. The token is in this response and is never shown again."""
    key, token = service.create_key(
        session,
        body.name,
        body.role,
        expires_in_days=body.expires_in_days,
        project_ids=body.project_ids,
    )
    return ApiKeyCreated(
        **ApiKeyRead.model_validate(key).model_dump(),
        token=token,
        projects=service.granted_projects(session, key),
    )


@router.get("")
def list_keys(session: SessionDependency, principal: Administrator) -> list[ApiKeyRead]:
    return [ApiKeyRead.model_validate(key) for key in service.list_keys(session)]


@router.post("/{key_id}/projects/{project_id}", status_code=204)
def grant(
    key_id: UUID, project_id: UUID, session: SessionDependency, principal: Administrator
) -> None:
    """Let a key reach one project."""
    key = service.get_key(session, key_id)
    service.grant_project(session, key, project_id)
    session.commit()


@router.delete("/{key_id}", status_code=200)
def revoke(key_id: UUID, session: SessionDependency, principal: Administrator) -> ApiKeyRead:
    """Revoke a key. It stays in the table so that the audit log still names it."""
    return ApiKeyRead.model_validate(service.revoke_key(session, key_id))
