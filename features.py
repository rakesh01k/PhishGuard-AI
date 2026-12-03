"""Reusable, network-free URL text feature extraction.

The exact same transformer is stored inside the sklearn Pipeline used by the
training script and API. No URL is fetched: this keeps inference immediate and
avoids exposing user URLs to third-party hosts.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SUSPICIOUS_TLDS = {"zip", "mov", "xyz", "top", "click", "work", "country", "gq", "tk", "ml", "cf", "ga"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "shorturl.at", "rebrand.ly"}
SUSPICIOUS_WORDS = ("login", "verify", "secure", "account", "update", "bank", "paypal", "signin", "confirm", "password", "wallet")
BRANDS = ("paypal", "apple", "microsoft", "google", "amazon", "facebook", "instagram", "netflix", "bank", "icloud")
KNOWN_LEGITIMATE_DOMAINS = {"apple.com", "google.com", "youtube.com", "microsoft.com", "amazon.com", "facebook.com", "instagram.com", "netflix.com", "lpu.in"}
SPECIALS = "@?=&%#~"
FEATURE_NAMES = (
    "url_length hostname_length path_length query_length dots hyphens underscores slashes digits letters special_chars "
    "digit_ratio letter_ratio url_entropy hostname_entropy subdomains host_is_ip uses_https has_at double_slash_in_path "
    "port_present suspicious_tld is_shortener suspicious_keyword_count brand_in_subdomain_or_path has_punycode "
    "longest_word_length token_count percent_encoding_count path_depth file_extension_present"
).split()


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    n = len(value)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def _parse(raw: object):
    text = "" if raw is None or (isinstance(raw, float) and math.isnan(raw)) else str(raw).strip()
    # Tolerate common user input without a scheme. Malformed input still gets
    # deterministic text features; API validation handles clearly invalid data.
    candidate = text if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text) else "http://" + text
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port
    except ValueError:
        parts, host, port = urlsplit("http://"), "", None
    return text, parts, host, port


def is_known_legitimate_domain(raw: object) -> bool:
    """Exact trusted-domain policy helper; suffix matching blocks lookalike hosts."""
    _, _, host, _ = _parse(raw)
    return any(host == domain or host.endswith("." + domain) for domain in KNOWN_LEGITIMATE_DOMAINS)


def extract_url_features(raw: object) -> dict[str, float]:
    text, parts, host, port = _parse(raw)
    path, query = parts.path or "", parts.query or ""
    labels = host.split(".") if host else []
    tld = labels[-1] if len(labels) > 1 else ""
    try:
        ipaddress.ip_address(host)
        host_is_ip = 1
    except ValueError:
        host_is_ip = 0
    lower = text.lower()
    authority_domain = ".".join(labels[-2:]) if len(labels) >= 2 else host
    other_host = ".".join(labels[:-2]) if len(labels) > 2 else ""
    path_and_subdomain = (other_host + " " + path).lower()
    words = re.findall(r"[a-z0-9]+", lower)
    path_parts = [part for part in path.split("/") if part]
    last_path = path_parts[-1] if path_parts else ""
    file_ext = bool(re.search(r"\.[a-zA-Z0-9]{1,8}$", last_path))
    counts = Counter(text)
    n = max(1, len(text))
    return {
        "url_length": len(text), "hostname_length": len(host), "path_length": len(path), "query_length": len(query),
        "dots": text.count("."), "hyphens": text.count("-"), "underscores": text.count("_"), "slashes": text.count("/"),
        "digits": sum(c.isdigit() for c in text), "letters": sum(c.isalpha() for c in text),
        "special_chars": sum(text.count(c) for c in SPECIALS), "digit_ratio": sum(c.isdigit() for c in text) / n,
        "letter_ratio": sum(c.isalpha() for c in text) / n, "url_entropy": _entropy(lower), "hostname_entropy": _entropy(host),
        "subdomains": max(0, len(labels) - 2), "host_is_ip": host_is_ip, "uses_https": int(parts.scheme.lower() == "https"),
        "has_at": int("@" in text), "double_slash_in_path": int("//" in path), "port_present": int(port is not None),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS), "is_shortener": int(host in SHORTENERS),
        "suspicious_keyword_count": sum(lower.count(word) for word in SUSPICIOUS_WORDS),
        "brand_in_subdomain_or_path": int(any(re.search(rf"\b{re.escape(brand)}\b", path_and_subdomain) for brand in BRANDS)
                                               and not any(brand in authority_domain for brand in BRANDS)),
        "has_punycode": int("xn--" in host), "longest_word_length": max(map(len, words), default=0),
        "token_count": len(words), "percent_encoding_count": len(re.findall(r"%[0-9a-fA-F]{2}", text)),
        "path_depth": len(path_parts), "file_extension_present": int(file_ext),
    }


class UrlFeatureExtractor(BaseEstimator, TransformerMixin):
    """Convert raw URL strings into a deterministic numeric DataFrame."""
    def __init__(self, drop_features=()):
        self.drop_features = drop_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = list(X.iloc[:, 0] if isinstance(X, pd.DataFrame) else X)
        columns = [name for name in FEATURE_NAMES if name not in self.drop_features]
        return pd.DataFrame([{key: value for key, value in extract_url_features(raw).items() if key in columns}
                             for raw in values], columns=columns)

    def get_feature_names_out(self, input_features=None):
        return [name for name in FEATURE_NAMES if name not in self.drop_features]
