"""SHA-256 and byte-size checkpoint verification utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

from backend.core.exceptions import CheckpointError


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream-compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointVerifier:
    """Caches verified (path, size, mtime_ns) -> sha256 to avoid redundant hashing."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._cache: Dict[tuple[str, int, int], str] = {}

    def verify_file(
        self,
        path: Path,
        *,
        expected_sha256: Optional[str] = None,
        expected_bytes: Optional[int] = None,
        label: str = "checkpoint",
    ) -> str:
        if not path.is_file():
            raise CheckpointError(
                f"Required {label} file is missing.",
                code="checkpoint_missing",
                status_code=503,
                detail={"label": label, "filename": path.name},
            )
        st = path.stat()
        if expected_bytes is not None and st.st_size != expected_bytes:
            raise CheckpointError(
                f"Size mismatch for {label}: got {st.st_size} bytes, expected {expected_bytes}.",
                code="checkpoint_size_mismatch",
                status_code=500,
                detail={"label": label, "filename": path.name, "actual_bytes": st.st_size, "expected_bytes": expected_bytes},
            )
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        digest = self._cache.get(key)
        if digest is None:
            digest = compute_sha256(path)
            self._cache[key] = digest

        if self.enabled and expected_sha256:
            if digest.lower() != expected_sha256.lower():
                raise CheckpointError(
                    f"SHA-256 checksum mismatch for {label}.",
                    code="checkpoint_hash_mismatch",
                    status_code=500,
                    detail={
                        "label": label,
                        "filename": path.name,
                        "actual_sha256": digest,
                        "expected_sha256": expected_sha256,
                    },
                )
        return digest

    def invalidate(self) -> None:
        self._cache.clear()
