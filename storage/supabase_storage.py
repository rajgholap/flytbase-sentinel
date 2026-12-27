from __future__ import annotations

import logging
from typing import Optional

import requests

from storage.base import BaseMediaStorage

logger = logging.getLogger(__name__)


class SupabaseStorageAdapter(BaseMediaStorage):
    """Optional Supabase Storage REST adapter for persistent frame/media references."""

    def __init__(
        self, supabase_url: str, supabase_key: str, bucket: str = "sentinel-media"
    ) -> None:
        if not supabase_url or not supabase_key:
            raise ValueError("Supabase URL and key are required.")
        self.base_url = supabase_url.rstrip("/")
        self.supabase_key = supabase_key
        self.bucket = bucket

    @property
    def provider_name(self) -> str:
        return "supabase"

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.supabase_key}",
            "apikey": self.supabase_key,
        }
        if content_type:
            headers["Content-Type"] = content_type
            headers["x-upsert"] = "true"
        return headers

    def save_bytes(
        self, object_path: str, data: bytes, content_type: str = "image/jpeg"
    ) -> str:
        clean = object_path.replace("\\", "/").lstrip("/")
        endpoint = f"{self.base_url}/storage/v1/object/{self.bucket}/{clean}"
        resp = requests.post(
            endpoint, data=data, headers=self._headers(content_type), timeout=15
        )
        resp.raise_for_status()
        return f"supabase://{self.bucket}/{clean}"

    def load_bytes(self, reference: str) -> Optional[bytes]:
        prefix = f"supabase://{self.bucket}/"
        if not reference.startswith(prefix):
            return None
        clean = reference[len(prefix) :]
        endpoint = f"{self.base_url}/storage/v1/object/{self.bucket}/{clean}"
        try:
            resp = requests.get(endpoint, headers=self._headers(), timeout=15)
            if resp.status_code == 200:
                return resp.content
        except requests.RequestException as exc:
            logger.warning("Supabase download failed: %s", exc)
        return None

    def delete(self, reference: str) -> bool:
        prefix = f"supabase://{self.bucket}/"
        if not reference.startswith(prefix):
            return False
        clean = reference[len(prefix) :]
        endpoint = f"{self.base_url}/storage/v1/object/{self.bucket}/{clean}"
        try:
            resp = requests.delete(endpoint, headers=self._headers(), timeout=15)
            return resp.status_code in (200, 204)
        except requests.RequestException as exc:
            logger.warning("Supabase delete failed: %s", exc)
            return False
