from __future__ import annotations

import hashlib
import os
import stat
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..types import KeystoneError


class CopyError(KeystoneError):
    pass


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    if chunk_size < 1 or chunk_size > 16 * 1024 * 1024:
        raise CopyError("chunk_size must be between 1 byte and 16 MiB", pointer="chunk_size")
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CopyReceipt:
    path: str
    size: int
    sha256: str


class BundleCopier:
    def __init__(self, *, chunk_size: int = 1024 * 1024, max_parallel: int = 2) -> None:
        if not 1 <= chunk_size <= 16 * 1024 * 1024:
            raise CopyError("chunk_size must be between 1 byte and 16 MiB", pointer="chunk_size")
        if not 1 <= max_parallel <= 8:
            raise CopyError("max_parallel must be between 1 and 8", pointer="max_parallel")
        self.chunk_size = chunk_size
        self.max_parallel = max_parallel

    def copy(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        expected_size: int,
        expected_sha256: str,
    ) -> CopyReceipt:
        source_path, destination_path = Path(source), Path(destination)
        if type(expected_size) is not int or expected_size < 0:
            raise CopyError("expected_size must be a non-negative integer", pointer="size")
        if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
            raise CopyError("expected_sha256 must be lowercase SHA-256", pointer="sha256")
        try:
            before = source_path.stat(follow_symlinks=False)
        except OSError as exc:
            raise CopyError("source cannot be stated", pointer=str(source_path)) from exc
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise CopyError("source must be a regular, single-link file", pointer=str(source_path))
        if before.st_size != expected_size:
            raise CopyError("source size differs from the inventory", pointer=str(source_path))
        if source_path.absolute() == destination_path.absolute():
            raise CopyError("source and destination must differ", pointer=str(destination_path))
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination_path.with_name(f".{destination_path.name}.{uuid.uuid4().hex}.tmp")
        digest = hashlib.sha256()
        copied = 0
        try:
            with source_path.open("rb") as input_file, temporary.open("xb") as output_file:
                while chunk := input_file.read(self.chunk_size):
                    output_file.write(chunk)
                    digest.update(chunk)
                    copied += len(chunk)
                    if copied > expected_size:
                        raise CopyError("source grew while being copied", pointer=str(source_path))
                output_file.flush()
                os.fsync(output_file.fileno())
            after = source_path.stat(follow_symlinks=False)
            unchanged = (
                copied == expected_size
                and after.st_size == before.st_size
                and after.st_mtime_ns == before.st_mtime_ns
                and after.st_ctime_ns == before.st_ctime_ns
                and after.st_mode == before.st_mode
                and after.st_ino == before.st_ino
                and after.st_dev == before.st_dev
            )
            if not unchanged:
                raise CopyError("source was truncated or changed while being copied", pointer=str(source_path))
            if digest.hexdigest() != expected_sha256:
                raise CopyError("copied bytes differ from the inventory", pointer=str(source_path))
            os.replace(temporary, destination_path)
            self._fsync_directory(destination_path.parent)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return CopyReceipt(str(destination_path), copied, digest.hexdigest())

    def copy_many(self, jobs: Iterable[tuple[str | Path, str | Path, int, str]]) -> list[CopyReceipt]:
        pending = list(jobs)
        if len(pending) > 4096:
            raise CopyError("a copy batch is limited to 4096 files", pointer="files")
        with ThreadPoolExecutor(max_workers=min(self.max_parallel, max(1, len(pending))), thread_name_prefix="ks-copy") as pool:
            futures = [
                pool.submit(self.copy, source, destination, expected_size=size, expected_sha256=sha256)
                for source, destination, size, sha256 in pending
            ]
            return [future.result() for future in futures]

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


__all__ = ["BundleCopier", "CopyError", "CopyReceipt", "sha256_file"]
