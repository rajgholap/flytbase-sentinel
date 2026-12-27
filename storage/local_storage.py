from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from storage.base import BaseMediaStorage


class LocalTempStorage(BaseMediaStorage):
    """Stores preview frames temporarily on local filesystem (never inside DB)."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or (Path(tempfile.gettempdir()) / "flytbase_sentinel_media")
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider_name(self) -> str:
        return "local_temp"

    def _safe_path(self, object_path: str) -> Path:
        clean = object_path.replace("\\", "/").lstrip("/")
        candidate = (self.base_dir / clean).resolve()
        if not str(candidate).startswith(str(self.base_dir.resolve())):
            raise ValueError("Unsafe storage path traversal attempt blocked.")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def save_bytes(
        self, object_path: str, data: bytes, content_type: str = "image/jpeg"
    ) -> str:
        path = self._safe_path(object_path)
        path.write_bytes(data)
        return str(path)

    def load_bytes(self, reference: str) -> Optional[bytes]:
        path = Path(reference)
        if not path.exists():
            return None
        return path.read_bytes()

    def delete(self, reference: str) -> bool:
        path = Path(reference)
        if path.exists():
            path.unlink()
            return True
        return False
