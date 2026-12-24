"""API keys: hashing, expiry, revocation and the projects a key reaches."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from nexus.accounts.models import ApiKey
from nexus.accounts.service import (
    PREFIX,
    authenticate,
    create_key,
    get_key,
    grant_project,
    granted_projects,
    hash_token,
    list_keys,
    revoke_key,
)
from nexus.core.errors import ConflictError, NotFoundError
from nexus.projects.service import create_project

pytestmark = pytest.mark.integration


def test_a_new_key_returns_a_token_that_is_not_stored(session: Session) -> None:
    key, token = create_key(session, "first", "reader")
    assert token.startswith(PREFIX)
    assert len(token) > 40
    assert key.token_hash == hash_token(token)
    assert token not in repr(key)
    stored = session.get(ApiKey, key.id)
    assert stored is not None
    assert token not in str(stored.token_hash)


def test_a_token_identifies_its_key(session: Session) -> None:
    key, token = create_key(session, "reader", "reader")
    found = authenticate(session, token)
    assert found is not None
    assert found.id == key.id
    assert found.last_used_at is not None


@pytest.mark.parametrize("wrong", ["", "nxs_nope", "Bearer nxs_nope"])
def test_an_unknown_token_identifies_nobody(session: Session, wrong: str) -> None:
    create_key(session, "reader", "reader")
    assert authenticate(session, wrong) is None


def test_a_revoked_key_stops_working_but_stays_on_record(session: Session) -> None:
    key, token = create_key(session, "temp", "writer")
    revoke_key(session, key.id)
    assert authenticate(session, token) is None
    assert [k.id for k in list_keys(session)] == [key.id]


def test_revoking_twice_keeps_the_first_time(session: Session) -> None:
    key, _ = create_key(session, "temp", "writer")
    first = revoke_key(session, key.id).revoked_at
    assert revoke_key(session, key.id).revoked_at == first


def test_an_expired_key_stops_working(session: Session) -> None:
    key, token = create_key(session, "short", "reader", expires_in_days=1)
    assert authenticate(session, token) is not None
    key.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    session.commit()
    assert authenticate(session, token) is None


def test_two_keys_cannot_share_a_name(session: Session) -> None:
    create_key(session, "same", "reader")
    with pytest.raises(ConflictError):
        create_key(session, "same", "reader")


def test_a_role_outside_the_three_is_refused(session: Session) -> None:
    with pytest.raises(ValueError, match="role must be one of"):
        create_key(session, "odd", "superuser")  # type: ignore[arg-type]


def test_grants_name_the_projects_a_key_reaches(session: Session) -> None:
    project = create_project(session, "p")
    session.commit()
    key, _ = create_key(session, "scoped", "writer", project_ids=[project.id])
    assert granted_projects(session, key) == [project.id]
    grant_project(session, key, project.id)
    assert granted_projects(session, key) == [project.id]


def test_a_grant_for_an_unknown_project_is_refused(session: Session) -> None:
    key, _ = create_key(session, "scoped", "writer")
    with pytest.raises(NotFoundError):
        grant_project(session, key, uuid4())


def test_an_unknown_key_id_is_reported(session: Session) -> None:
    with pytest.raises(NotFoundError):
        get_key(session, uuid4())
