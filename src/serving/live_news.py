"""Licensed live article text supplied by The Guardian Open Platform."""
from __future__ import annotations

import os
from urllib.parse import quote

import httpx


class LiveNewsError(RuntimeError):
    pass


class GuardianClient:
    base_url = "https://content.guardianapis.com"

    def __init__(self, api_key: str | None = None, timeout: float = 10.0):
        # Guardian documents `test` for development. A personal developer key is
        # recommended for a stable 500-request/day non-commercial allowance.
        self.api_key = api_key or os.getenv("GUARDIAN_API_KEY", "test")
        self.timeout = timeout

    def _get(self, path: str, params: dict) -> dict:
        try:
            response = httpx.get(
                f"{self.base_url}/{path.lstrip('/')}",
                params={**params, "api-key": self.api_key, "format": "json"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()["response"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LiveNewsError(f"Live news is temporarily unavailable: {exc}") from exc
        if payload.get("status") != "ok":
            raise LiveNewsError("The live-news provider returned an error")
        return payload

    def search(self, interests: list[str], limit: int = 10) -> list[dict]:
        terms = [value.replace("_", " ") for value in interests if value][:5]
        params = {
            "page-size": min(max(limit, 1), 30),
            "order-by": "newest",
            "show-fields": "headline,trailText,bodyText,thumbnail,byline",
            "type": "article",
        }
        if terms:
            params["q"] = " OR ".join(terms)
        payload = self._get("search", params)
        return [self._normalize(item, include_body=False) for item in payload.get("results", [])]

    def article(self, content_id: str) -> dict:
        if not content_id or ".." in content_id:
            raise LiveNewsError("Invalid live article ID")
        payload = self._get(
            quote(content_id, safe="/"),
            {"show-fields": "headline,trailText,bodyText,thumbnail,byline"},
        )
        content = payload.get("content")
        if not content:
            raise LiveNewsError("Live article not found")
        return self._normalize(content, include_body=True)

    @staticmethod
    def _normalize(item: dict, include_body: bool) -> dict:
        fields = item.get("fields") or {}
        output = {
            "article_id": item.get("id", ""),
            "title": fields.get("headline") or item.get("webTitle", "Untitled"),
            "abstract": fields.get("trailText", ""),
            "category": item.get("sectionName", "Live news"),
            "published_at": item.get("webPublicationDate"),
            "byline": fields.get("byline", ""),
            "thumbnail": fields.get("thumbnail", ""),
            "publisher_url": item.get("webUrl", ""),
            "source": "The Guardian",
        }
        if include_body:
            output["body"] = fields.get("bodyText", "")
        return output
