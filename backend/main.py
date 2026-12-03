"""FastAPI serving layer. It loads the serialized pipeline once at startup."""
from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phishguard.features import extract_url_features, is_known_legitimate_domain  # noqa: E402
from backend.threat_intel import lookup_url as safe_browsing_lookup  # noqa: E402

# Let a local, gitignored root .env supply credentials without putting them in
# code. Real process environment variables win; known copy/paste placeholders
# are ignored so a stale shell placeholder cannot override the saved key.
_PLACEHOLDER_KEYS = {
    "your_api_key", "your-api-key", "your-actual-key", "paste-your-real-key-here",
    "your_api_key_here", "insert_your_api_key_here", "your-key", "<your-api-key>",
}
local_env_path = ROOT / ".env"
if local_env_path.exists():
    for line in local_env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip().strip("\"'")
        current = os.getenv(name, "").strip().lower()
        if name and (not current or current in _PLACEHOLDER_KEYS):
            os.environ[name] = value

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("phishguard")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model_pipeline.joblib"))
METRICS_PATH = ROOT / "models" / "metrics.json"
try:
    saved_metrics = __import__("json").loads(METRICS_PATH.read_text())
    default_version = saved_metrics.get("selected_model", "trained-model")
except (OSError, ValueError):
    default_version = "untrained"
VERSION = os.getenv("MODEL_VERSION", default_version)
SAFE_BROWSING_API_KEY = os.getenv("GOOGLE_SAFE_BROWSING_API_KEY", "").strip()
PLACEHOLDER_API_KEYS = _PLACEHOLDER_KEYS
SAFE_BROWSING_ENABLED = (
    os.getenv("GOOGLE_SAFE_BROWSING_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
    and bool(SAFE_BROWSING_API_KEY)
    and SAFE_BROWSING_API_KEY.lower() not in PLACEHOLDER_API_KEYS
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    if MODEL_PATH.exists():
        try:
            app.state.model = joblib.load(MODEL_PATH)
            logger.info("Loaded model pipeline from %s", MODEL_PATH)
        except Exception:
            logger.exception("Could not load model pipeline")
    else:
        logger.warning("Model artifact missing at %s; prediction endpoint unavailable", MODEL_PATH)
    yield


app = FastAPI(title="PhishGuard AI API", version="1.0.0", lifespan=lifespan)
origins = [item.strip() for item in os.getenv("FRONTEND_ORIGIN", "http://localhost:5173").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])


class PredictRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def basic_url_sanity(cls, value: str):
        value = value.strip()
        if not value or not any(char.isalnum() for char in value) or " " in value:
            raise ValueError("Enter a URL without spaces, such as https://example.com")
        if value.startswith(("javascript:", "data:")):
            raise ValueError("Only web URLs are accepted")
        return value


@app.get("/health")
def health():
    loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_loaded": loaded, "model_version": VERSION,
            "online_lookup_enabled": SAFE_BROWSING_ENABLED}


FEATURE_LABELS = {
    "url_length": "overall URL length", "hostname_length": "hostname length", "path_length": "path length",
    "query_length": "query length", "dots": "dot count", "hyphens": "hyphen count", "underscores": "underscore count",
    "slashes": "slash count", "digits": "digit count", "letters": "letter count", "special_chars": "special-character count",
    "digit_ratio": "digit ratio", "letter_ratio": "letter ratio", "url_entropy": "URL character entropy",
    "hostname_entropy": "hostname character entropy", "subdomains": "subdomain count", "host_is_ip": "IP-address hostname",
    "has_at": "@ symbol", "double_slash_in_path": "double slash in path", "port_present": "explicit port",
    "suspicious_tld": "TLD category", "is_shortener": "URL-shortener domain", "suspicious_keyword_count": "suspicious-keyword count",
    "brand_in_subdomain_or_path": "brand name outside registered domain", "has_punycode": "punycode hostname",
    "longest_word_length": "longest token length", "token_count": "token count", "percent_encoding_count": "percent-encoding count",
    "path_depth": "path depth", "file_extension_present": "file-extension flag",
}


def top_signals(url: str, model=None, model_probability=None):
    if is_known_legitimate_domain(url):
        return ["Hostname matches a built-in trusted-domain list; this cannot detect a compromised site."]
    # Report local model effects by replacing one scaled feature at a time
    # with its training median (zero after standardization). These are model
    # sensitivities, not causal explanations, and they are not additive.
    if model_probability is not None and hasattr(model, "named_steps"):
        steps = model.named_steps
        if all(name in steps for name in ("url_features", "imputer", "scale", "classifier")):
            try:
                raw = steps["url_features"].transform([url])
                imputed = steps["imputer"].transform(raw)
                scaled = steps["scale"].transform(imputed)
                classifier = steps["classifier"]
                feature_names = list(raw.columns)
                medians = dict(zip(feature_names, steps["imputer"].statistics_))
                values = raw.iloc[0].to_dict()
                effects = []
                for index, feature in enumerate(feature_names):
                    neutralized = scaled.copy()
                    neutralized[0, index] = 0.0
                    counterfactual = float(classifier.predict_proba(neutralized)[0][1])
                    decrease = float(model_probability) - counterfactual
                    if decrease >= 0.015:
                        effects.append((decrease, feature, values[feature], medians[feature], counterfactual))
                effects.sort(reverse=True)
                if effects:
                    return [
                        f"Ablation estimate: {FEATURE_LABELS.get(feature, feature)} = {value} raised the model score by {decrease*100:.1f} percentage points; replacing it with the training median ({median:g}) lowers the score to {counterfactual*100:.1f}%."
                        for decrease, feature, value, median, counterfactual in effects[:3]
                    ]
            except Exception:
                logger.exception("Could not calculate local feature effects")
    f = extract_url_features(url)
    observations = []
    if f["url_length"] > 100: observations.append("URL is unusually long")
    if f["host_is_ip"]: observations.append("Hostname is an IP address")
    if f["has_at"]: observations.append("URL contains an @ symbol")
    if f["suspicious_keyword_count"]: observations.append(f"URL contains {int(f['suspicious_keyword_count'])} security/account keyword(s)")
    if f["brand_in_subdomain_or_path"]: observations.append("A brand name appears outside the registered domain")
    if f["is_shortener"]: observations.append("Hostname is a known URL shortener")
    if f["has_punycode"]: observations.append("Hostname contains punycode")
    if f["percent_encoding_count"] > 2: observations.append("URL contains multiple percent-encoded characters")
    if not observations: observations.append("No single feature strongly explains the score; the model combined several weak patterns.")
    return observations[:3]


@app.post("/predict")
def predict(request: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available. Place a trained pipeline at models/model_pipeline.joblib.")
    try:
        model_probability = float(model.predict_proba([request.url])[0][1])
        probability = model_probability
        reputation = {"provider": "Google Safe Browsing", "status": "disabled", "threat_types": []}
        if SAFE_BROWSING_ENABLED:
            reputation = {"provider": "Google Safe Browsing", **safe_browsing_lookup(request.url, SAFE_BROWSING_API_KEY)}
            if reputation["status"] == "match":
                # A current threat-list match takes precedence over the local
                # classifier and the trusted-domain false-positive guard.
                probability = max(probability, 0.99)
        # This small policy layer prevents obvious false alarms on established
        # domains. It is hostname-based, not a claim of proof or live verification.
        if reputation["status"] != "match" and is_known_legitimate_domain(request.url):
            probability = min(probability, 0.05)
        label = int(probability >= 0.5)
        risk = "high" if probability >= .75 else "medium" if probability >= .4 else "low"
        source = "google_safe_browsing" if reputation["status"] == "match" else "trusted_domain_rule" if is_known_legitimate_domain(request.url) else "url_model"
        signals = ([f"Google Safe Browsing reports this URL as unsafe ({', '.join(reputation.get('threat_types') or ['threat'])})."]
                   if reputation["status"] == "match" else top_signals(request.url, model, model_probability))
        return {"url": request.url, "prediction": "phishing" if label else "legitimate", "label": label,
                "probability_phishing": probability, "confidence": max(probability, 1-probability),
                "model_probability_phishing": model_probability, "prediction_source": source,
                "reputation_check": reputation, "risk_level": risk, "top_signals": signals, "model_version": VERSION}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Check the model artifact and server logs.") from exc
