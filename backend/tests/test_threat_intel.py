"""Safe Browsing adapter tests use a stub response, never contact Google."""
from backend import threat_intel


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_lookup_posts_url_and_returns_threat_types(monkeypatch):
    seen = {}

    def fake_post(url, *, params, json, timeout):
        seen.update(endpoint=url, params=params, body=json, timeout=timeout)
        return FakeResponse({"matches": [{"threatType": "SOCIAL_ENGINEERING"}]})

    monkeypatch.setattr(threat_intel.httpx, "post", fake_post)
    result = threat_intel.lookup_url("https://example.test/path", "secret-test-key")
    assert result == {"status": "match", "threat_types": ["SOCIAL_ENGINEERING"]}
    assert seen["body"]["threatInfo"]["threatEntries"] == [{"url": "https://example.test/path"}]
    assert seen["params"]["key"] == "secret-test-key"


def test_lookup_returns_no_match(monkeypatch):
    monkeypatch.setattr(threat_intel.httpx, "post", lambda *args, **kwargs: FakeResponse({}))
    assert threat_intel.lookup_url("https://example.test", "test-key") == {
        "status": "no_match", "threat_types": []}
