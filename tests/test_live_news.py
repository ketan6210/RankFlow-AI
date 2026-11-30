from src.serving.live_news import GuardianClient


def test_guardian_result_normalization():
    item = {
        "id": "world/example",
        "sectionName": "World news",
        "webTitle": "Example",
        "webPublicationDate": "2026-08-21T12:00:00Z",
        "webUrl": "https://www.theguardian.com/world/example",
        "fields": {"headline": "Readable headline", "trailText": "Summary", "bodyText": "Full text."},
    }
    result = GuardianClient._normalize(item, include_body=True)
    assert result["article_id"] == "world/example"
    assert result["title"] == "Readable headline"
    assert result["body"] == "Full text."
    assert result["source"] == "The Guardian"


def test_guardian_search_uses_interests(monkeypatch):
    captured = {}
    client = GuardianClient("fake")
    def fake_get(path, params):
        captured.update(params)
        return {"results": []}
    monkeypatch.setattr(client, "_get", fake_get)
    assert client.search(["sports", "technology"], 7) == []
    assert captured["q"] == "sports OR technology"
    assert captured["page-size"] == 7
