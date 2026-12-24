from io import BytesIO
from pathlib import Path

import pytest

from nexus.core.errors import InvalidInputError, StorageError
from nexus.core.storage import LocalObjectStore


@pytest.fixture
def local(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "objects")


def test_round_trip_is_content_addressed_and_idempotent(local: LocalObjectStore) -> None:
    first, second = local.put_bytes(b"data"), local.put_bytes(b"data")
    assert first == second
    assert first.key.endswith(first.sha256)
    assert local.verified_path(first.key).read_bytes() == b"data"


def test_stored_files_are_read_only(local: LocalObjectStore) -> None:
    path = local.verified_path(local.put_bytes(b"data").key)
    assert path.stat().st_mode & 0o222 == 0


def test_size_limit_is_enforced_while_reading(local: LocalObjectStore) -> None:
    with (
        local.staging_directory() as directory,
        pytest.raises(InvalidInputError, match="larger than"),
    ):
        local.stage(BytesIO(b"x" * 11), directory, max_bytes=10)


def test_staging_directory_is_removed_after_an_error(
    local: LocalObjectStore, tmp_path: Path
) -> None:
    with (
        pytest.raises(InvalidInputError),
        local.staging_directory() as directory,
    ):
        local.stage(BytesIO(b"secret"), directory, max_bytes=1)
    assert list((tmp_path / "objects" / "staging").iterdir()) == []


def test_tampering_is_detected(local: LocalObjectStore) -> None:
    stored = local.put_bytes(b"data")
    path = local.verified_path(stored.key)
    path.chmod(0o600)
    path.write_bytes(b"changed")
    with pytest.raises(StorageError, match="checksum"):
        local.verified_path(stored.key)


@pytest.mark.parametrize(
    "key", ["../../etc/passwd", "/etc/passwd", "sha256/ab/../../x", "sha256/00/" + "ab" * 32, ""]
)
def test_malformed_keys_cannot_reach_other_files(local: LocalObjectStore, key: str) -> None:
    with pytest.raises(StorageError, match="Malformed"):
        local.verified_path(key)


def test_missing_object_is_reported(local: LocalObjectStore) -> None:
    with pytest.raises(StorageError, match="missing"):
        local.verified_path("sha256/ab/" + "ab" * 32)
