"""Optional Google Safe Browsing Lookup API adapter.

This intentionally sends the submitted URL only when the caller explicitly
enables the integration and provides an API key. Keep it off for private URLs.
"""
from __future__ import annotations

import httpx
import logging

# The provider API key is sent as a query parameter by this API version.
# Suppress httpx request logging so credentials are not written to console logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

ENDPOINT = "https://safebrowsing.googleapis.com/v4/threatMatches:find"


def lookup_url(url: str, api_key: str, timeout: float = 4.0) -> dict:
    """Return match/no_match/unavailable without exposing provider errors or keys."""
    request = {
        "client": {"clientId": "phishguard-ai", "clientVersion": "1.0.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        response = httpx.post(ENDPOINT, params={"key": api_key}, json=request, timeout=timeout)
        response.raise_for_status()
        matches = response.json().get("matches", [])
        threat_types = sorted({str(match.get("threatType", "UNKNOWN")) for match in matches})
        return {"status": "match" if matches else "no_match", "threat_types": threat_types}
    except httpx.HTTPStatusError as exc:  # Do not expose response bodies or request metadata.
        status = exc.response.status_code
        if status in (400, 403):
            error_type = "invalid_api_key_or_api_disabled"
        elif status == 429:
            error_type = "quota_exceeded"
        else:
            error_type = "provider_http_error"
        return {"status": "unavailable", "threat_types": [], "error_type": error_type}
    except httpx.TimeoutException:
        return {"status": "unavailable", "threat_types": [], "error_type": "timeout"}
    except httpx.RequestError:
        return {"status": "unavailable", "threat_types": [], "error_type": "network_error"}
    except (ValueError, KeyError, TypeError):
        return {"status": "unavailable", "threat_types": [], "error_type": "invalid_provider_response"}
    except Exception:  # Provider issues should never hide the local model result.
        return {"status": "unavailable", "threat_types": [], "error_type": "provider_error"}
