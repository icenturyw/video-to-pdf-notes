import json
import re

import requests

def _parse_retry_after_seconds(response: requests.Response, attempt: int) -> float:
    header = (response.headers.get("Retry-After") or "").strip()
    if header:
        try:
            return max(1.0, float(header))
        except ValueError:
            pass
    if response.status_code == 429:
        return min(60.0, 12.0 * attempt)
    return min(45.0, 2.0 * attempt)


def _response_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                return err.get("message") or json.dumps(err, ensure_ascii=False)
            return json.dumps(payload, ensure_ascii=False)
    except Exception:
        pass
    return (response.text or response.reason or f"HTTP {response.status_code}").strip()


def _summarize_payload(payload: object, limit: int = 600) -> str:
    try:
        text = json.dumps(payload, ensure_ascii=False)
    except Exception:
        text = str(payload)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]

