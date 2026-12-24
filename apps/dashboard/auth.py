"""Dashboard sign-in, using the same API keys.

The key lives in a cookie: HttpOnly so scripts can't read it, SameSite=Strict so other sites can't
use it, Secure outside development, and short-lived.
"""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Request, Response
from sqlalchemy.orm import Session

from apps.api.dependencies import Principal, get_session
from nexus.accounts.models import ROLES, Role
from nexus.accounts.service import authenticate, granted_projects
from nexus.core.config import Settings

COOKIE_NAME = "nexus_dashboard_key"
SESSION_HOURS = 12


class SignInRequiredError(Exception):
    pass


class RoleRequiredError(Exception):
    def __init__(self, needed: Role, held: Role) -> None:
        super().__init__(f"This page needs a {needed} key; this one is a {held} key")
        self.needed = needed
        self.held = held


def remember(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_HOURS * 3600,
        httponly=True,
        samesite="strict",
        secure=settings.app_env == "production",
        path="/",
    )


def forget(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="strict")


def sign_in_principal(session: Session, token: str) -> Principal | None:
    """None if the key is no good."""
    key = authenticate(session, token.strip())
    if key is None:
        return None
    return Principal(key=key, projects=frozenset(granted_projects(session, key)))


def get_viewer(request: Request, session: Annotated[Session, Depends(get_session)]) -> Principal:
    """Redirects to sign-in if there's no key."""
    token = request.cookies.get(COOKIE_NAME, "")
    principal = sign_in_principal(session, token) if token else None
    if principal is None:
        raise SignInRequiredError
    return principal


def require_viewer_role(minimum: Role) -> Callable[[Principal], Principal]:
    needed = ROLES.index(minimum)

    def check(viewer: Annotated[Principal, Depends(get_viewer)]) -> Principal:
        if ROLES.index(viewer.key.role) < needed:
            raise RoleRequiredError(minimum, viewer.key.role)
        return viewer

    return check


Viewer = Annotated[Principal, Depends(get_viewer)]
AdminViewer = Annotated[Principal, Depends(require_viewer_role("admin"))]
