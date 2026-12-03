"""PhishGuard AI URL-only phishing detection project."""

from .features import UrlFeatureExtractor, extract_url_features

__all__ = ["UrlFeatureExtractor", "extract_url_features"]
