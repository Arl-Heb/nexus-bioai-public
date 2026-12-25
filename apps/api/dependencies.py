"""Sessions, and who is calling."""

from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from nexus.accounts.models import ROLES, ApiKey, Role
from nexus.accounts.service import authenticate, granted_projects
from nexus.core.audit import acting_as
from nexus.core.config import Settings
from nexus.core.errors import AuthenticationError, AuthorizationError
from nexus.core.storage import LocalObjectStore


def get_session(request: Request) -> Iterator[Session]:
    """Anything uncommitted is rolled back."""
    with request.app.state.sessions() as session:
        yield session


def get_store(request: Request) -> LocalObjectStore:
    store: LocalObjectStore = request.app.state.store
    return store


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


@dataclass(frozen=True)
class Principal:
    key: ApiKey
    projects: frozenset[UUID]

    @property
    def is_admin(self) -> bool:
        return self.key.role == "admin"

    def may_reach(self, project_id: UUID) -> bool:
        """Admins reach everything."""
        return self.is_admin or project_id in self.projects

    def require(self, project_id: UUID) -> None:
        if not self.may_reach(project_id):
            raise AuthorizationError("This API key does not reach that project")

    def visible_projects(self) -> frozenset[UUID] | None:
        """None means all of them."""
        return None if self.is_admin else self.projects


_bearer = HTTPBearer(auto_error=False, description="An API key, as `Bearer nxs_...`")


def get_principal(
    session: Annotated[Session, Depends(get_session)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None,
) -> Principal:
    """Every route except the probes uses this."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError(
            "This endpoint needs an API key: send `Authorization: Bearer ...`"
        )
    key = authenticate(session, credentials.credentials)
    if key is None:
        raise AuthenticationError("That API key is not valid, has expired or was revoked")
    return Principal(key=key, projects=frozenset(granted_projects(session, key)))


async def identify(
    principal: Annotated[Principal, Depends(get_principal)],
) -> AsyncIterator[Principal]:
    """Name this key in the audit log for the whole request.

    Has to be async: a sync dependency runs in a thread with a copy of the context, so the endpoint
    would never see it.
    """
    with acting_as(principal.key.id):
        yield principal


def require_role(minimum: Role) -> Callable[[Principal], Principal]:
    needed = ROLES.index(minimum)

    def check(principal: Annotated[Principal, Depends(identify)]) -> Principal:
        if ROLES.index(principal.key.role) < needed:
            raise AuthorizationError(
                f"This endpoint needs a {minimum} key; this one is a {principal.key.role} key"
            )
        return principal

    return check


SessionDependency = Annotated[Session, Depends(get_session)]
Reader = Annotated[Principal, Depends(require_role("reader"))]
Writer = Annotated[Principal, Depends(require_role("writer"))]
Administrator = Annotated[Principal, Depends(require_role("admin"))]
StoreDependency = Annotated[LocalObjectStore, Depends(get_store)]
SettingsDependency = Annotated[Settings, Depends(get_app_settings)]
Limit = Annotated[int, Query(ge=1, le=100, description="Items on the page, at most 100")]
# Two routes default to 200: the activity feed, which a watching page asks for in one go, and a
# run's entities. A default nobody is allowed to type is a contract that reads as a lie, so the
# pages that want 200 say so rather than capping themselves at 100 and defaulting past it.
WideLimit = Annotated[int, Query(ge=1, le=200, description="Items on the page, at most 200")]
Offset = Annotated[int, Query(ge=0, le=1_000_000, description="Items to skip before the page")]
