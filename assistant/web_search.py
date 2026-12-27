from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchResponse(BaseModel):
    query: str
    success: bool
    results: list[WebSearchResult] = Field(default_factory=list)
    error: str | None = None


def search_web_ddg(query: str, max_results: int = 4, timeout: int = 8) -> WebSearchResponse:
    """Zero-key DuckDuckGo web search strictly for external reference/regulatory questions.

    Never used to fabricate property events, detections, or security alerts.
    """
    q = (query or "").strip()
    if not q:
        return WebSearchResponse(query=q, success=False, error="Empty search query.")
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore[no-redef]

        raw_hits: list[dict[str, Any]] = []
        with DDGS(timeout=timeout) as ddgs:
            try:
                raw_hits = list(ddgs.text(q, max_results=max_results, backend="duckduckgo,bing,yahoo"))
            except TypeError:
                raw_hits = list(ddgs.text(q, max_results=max_results))

        results = [
            WebSearchResult(
                title=str(h.get("title") or "Untitled result").strip(),
                url=str(h.get("href") or h.get("url") or "").strip(),
                snippet=str(h.get("body") or h.get("snippet") or "").strip(),
            )
            for h in raw_hits
            if h.get("href") or h.get("url")
        ]
        if not results:
            return WebSearchResponse(
                query=q,
                success=False,
                error="No web search results returned for this query.",
            )
        return WebSearchResponse(query=q, success=True, results=results)
    except ImportError:
        return WebSearchResponse(
            query=q,
            success=False,
            error="Optional package 'ddgs' is not installed. Run: pip install ddgs",
        )
    except Exception as exc:
        logger.warning("Web search failed: %s", type(exc).__name__)
        return WebSearchResponse(
            query=q,
            success=False,
            error=f"Web search unavailable ({type(exc).__name__}: {exc}).",
        )
