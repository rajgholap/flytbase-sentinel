from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class BaseMediaStorage(ABC):
    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def save_bytes(
        self, object_path: str, data: bytes, content_type: str = "image/jpeg"
    ) -> str: ...

    @abstractmethod
    def load_bytes(self, reference: str) -> Optional[bytes]: ...

    @abstractmethod
    def delete(self, reference: str) -> bool: ...
