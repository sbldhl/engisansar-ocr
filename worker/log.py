"""Structured log lines for the worker. One JSON object per line after the [ocr] prefix.

Safety rules:
- Any http(s) URL inside a value is replaced with <url>. A signed download link never reaches the log.
- Any registered secret string is masked.
"""
from __future__ import annotations

import json
import re
import sys
import time

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_secrets: list[str] = []


def register_secret(value: str) -> None:
    if value and len(value) >= 8 and value not in _secrets:
        _secrets.append(value)


def redact(text: str) -> str:
    out = _URL_RE.sub("<url>", str(text))
    for s in _secrets:
        out = out.replace(s, "***")
    return out


def brief_error(exc: BaseException, limit: int = 220) -> str:
    """'TypeName: first line of the message', with URLs and secrets removed. Safe to log and to send to the app."""
    first = (str(exc).strip().splitlines() or [""])[0]
    return redact(f"{type(exc).__name__}: {first}")[:limit]


def _clean(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return value


def log(event: str, **fields) -> None:
    record = {"event": event, "t": round(time.time(), 3), **_clean(fields)}
    print("[ocr] " + json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str), file=sys.stdout, flush=True)
