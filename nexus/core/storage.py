"""Files stored by SHA-256 and never overwritten. Client file names never touch the disk."""

import hashlib
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from nexus.core.errors import InvalidInputError, StorageError

_KEY = re.compile(r"sha256/([0-9a-f]{2})/([0-9a-f]{64})")
_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class StagedFile:
    """Not validated yet, don't trust it."""

    path: Path
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class StoredObject:
    key: str
    sha256: str
    size_bytes: int


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LocalObjectStore:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    @contextmanager
    def staging_directory(self) -> Iterator[Path]:
        """Private, deleted afterwards."""
        parent = self._root / "staging"
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=parent, ignore_cleanup_errors=True) as directory:
            yield Path(directory)

    def stage(self, source: BinaryIO, directory: Path, max_bytes: int | None = None) -> StagedFile:
        digest = hashlib.sha256()
        size = 0
        # mkstemp creates the file with owner-only permissions.
        descriptor, name = tempfile.mkstemp(dir=directory)
        with os.fdopen(descriptor, "wb") as target:
            while chunk := source.read(_CHUNK_BYTES):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    raise InvalidInputError(f"File is larger than the {max_bytes}-byte limit")
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        return StagedFile(Path(name), digest.hexdigest(), size)

    def promote(self, staged: StagedFile) -> StoredObject:
        """Fine to call twice with the same content."""
        key = f"sha256/{staged.sha256[:2]}/{staged.sha256}"
        destination = self._root / key
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not destination.exists():
            staged.path.chmod(0o400)
            staged.path.replace(destination)
        return StoredObject(key, staged.sha256, staged.size_bytes)

    def put_bytes(self, content: bytes) -> StoredObject:
        """For things we made ourselves, like reports."""
        with self.staging_directory() as directory:
            return self.promote(self.stage(BytesIO(content), directory))

    def existing_path(self, key: str) -> Path:
        """Checks the object is there, without reading it. `verified_path` reads it as well."""
        match = _KEY.fullmatch(key)
        if match is None or not match[2].startswith(match[1]):
            raise StorageError("Malformed storage key")
        path = self._root / key
        if not path.is_file():
            raise StorageError(f"Stored object {match[2]} is missing")
        return path

    def verified_path(self, key: str) -> Path:
        """Checks the content is still intact first."""
        path = self.existing_path(key)
        if sha256_of(path) != path.name:
            raise StorageError(f"Stored object {path.name} failed its checksum")
        return path
