"""API contract tests use a tiny in-memory estimator, never mock responses."""
from fastapi.testclient import TestClient
from backend.main import app
import backend.main as api


class TestModel:
    def predict_proba(self, urls):
        return [[0.12, 0.88] if "verify" in url.lower() else [0.91, 0.09] for url in urls]


def test_health():
    with TestClient(app) as client:
        app.state.model = TestModel()
        result = client.get("/health")
        assert result.status_code == 200
        assert result.json()["model_loaded"] is True


def test_predict_contract_for_both_classes():
    with TestClient(app) as client:
        app.state.model = TestModel()
        phishing = client.post("/predict", json={"url": "http://secure-paypal.verify-example.test/login"})
        legitimate = client.post("/predict", json={"url": "https://www.example.com/about"})
        assert phishing.json()["prediction"] == "phishing"
        assert phishing.json()["label"] == 1
        assert 0 <= phishing.json()["probability_phishing"] <= 1
        assert legitimate.json()["prediction"] == "legitimate"
        assert legitimate.json()["label"] == 0


def test_invalid_url_rejected():
    with TestClient(app) as client:
        assert client.post("/predict", json={"url": "   "}).status_code == 422


def test_safe_browsing_match_overrides_local_model_without_network(monkeypatch):
    monkeypatch.setattr(api, "SAFE_BROWSING_ENABLED", True)
    monkeypatch.setattr(api, "SAFE_BROWSING_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "safe_browsing_lookup", lambda url, key: {
        "status": "match", "threat_types": ["SOCIAL_ENGINEERING"]})
    with TestClient(app) as client:
        app.state.model = TestModel()
        result = client.post("/predict", json={"url": "https://listed.example/path"}).json()
        assert result["prediction"] == "phishing"
        assert result["probability_phishing"] >= 0.99
        assert result["prediction_source"] == "google_safe_browsing"
        assert result["reputation_check"]["status"] == "match"
        assert "Google Safe Browsing" in result["top_signals"][0]


def test_safe_browsing_failure_is_actionable_without_exposing_provider_details(monkeypatch):
    monkeypatch.setattr(api, "SAFE_BROWSING_ENABLED", True)
    monkeypatch.setattr(api, "SAFE_BROWSING_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "safe_browsing_lookup", lambda url, key: {
        "status": "unavailable", "threat_types": [],
        "error_type": "invalid_api_key_or_api_disabled"})
    with TestClient(app) as client:
        app.state.model = TestModel()
        result = client.post("/predict", json={"url": "https://ordinary.example/path"}).json()
        assert result["reputation_check"]["status"] == "unavailable"
        assert result["prediction"] == "legitimate"  # local model still supplies the result
