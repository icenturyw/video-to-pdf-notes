import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests

def normalize_source_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    raw = _expand_short_url(raw)
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower()
    if netloc in {"youtu.be"}:
        video_id = parsed.path.strip("/")
        query_dict = dict(parse_qsl(parsed.query, keep_blank_values=False))
        kept_pairs = [("v", video_id)] if video_id else []
        if query_dict.get("list"):
            kept_pairs.append(("list", query_dict["list"]))
        query = urlencode(kept_pairs)
        return urlunparse(("https", "www.youtube.com", "/watch", "", query, ""))

    if netloc in {"m.youtube.com", "youtube.com"}:
        netloc = "www.youtube.com"

    if netloc in {"www.youtube.com", "youtube-nocookie.com", "www.youtube-nocookie.com"}:
        if parsed.path.startswith("/shorts/"):
            video_id = parsed.path.split("/")[2] if len(parsed.path.split("/")) > 2 else ""
            kept_pairs = [("v", video_id)] if video_id else []
            query = urlencode(kept_pairs)
            return urlunparse(("https", "www.youtube.com", "/watch", "", query, ""))
        if parsed.path == "/watch":
            query_dict = dict(parse_qsl(parsed.query, keep_blank_values=False))
            kept_pairs = []
            if query_dict.get("v"):
                kept_pairs.append(("v", query_dict["v"]))
            if query_dict.get("list"):
                kept_pairs.append(("list", query_dict["list"]))
            query = urlencode(kept_pairs)
            return urlunparse(("https", "www.youtube.com", "/watch", "", query, ""))

    bv_match = re.search(r"/video/(BV[0-9A-Za-z]+)", parsed.path, flags=re.IGNORECASE)
    if netloc.endswith("bilibili.com") and bv_match:
        bv_id = bv_match.group(1)
        page = dict(parse_qsl(parsed.query, keep_blank_values=False)).get("p")
        kept_pairs = [("p", page)] if page else []
        query = urlencode(kept_pairs)
        return urlunparse(("https", "www.bilibili.com", f"/video/{bv_id}", "", query, ""))

    path = parsed.path.rstrip("/")
    query_pairs = parse_qsl(parsed.query, keep_blank_values=False)
    kept_pairs = []
    for key, value in query_pairs:
        if key.lower().startswith(("utm_", "si", "feature", "pp", "spm_id_from")):
            continue
        kept_pairs.append((key, value))
    query = urlencode(sorted(kept_pairs))
    return urlunparse((scheme, netloc, path, "", query, ""))


def _expand_short_url(raw: str) -> str:
    parsed = urlparse(raw)
    if parsed.netloc.lower() not in {"b23.tv", "youtu.be"}:
        return raw
    try:
        response = requests.head(raw, allow_redirects=True, timeout=5)
        final_url = response.url
        if final_url:
            return final_url
    except Exception:
        pass
    try:
        response = requests.get(raw, allow_redirects=True, timeout=5)
        final_url = response.url
        if final_url:
            return final_url
    except Exception:
        pass
    return raw

