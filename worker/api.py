"""Client for the EngiSansar worker API. The only secret this process holds is OCR_WORKER_SECRET."""
from __future__ import annotations

import time
from typing import Any

import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class Api:
    def __init__(self, base_url: str, secret: str, session: requests.Session | None = None, sleep=time.sleep):
        if not base_url.startswith("https://"):
            raise ValueError("APP_URL must be an https URL")
        self.url = base_url.rstrip("/") + "/api/ocr/worker"
        self.secret = secret
        self.http = session or requests.Session()
        self.sleep = sleep
        self.job_id = ""
        self.token = ""

    def call(self, action: str, **body: Any) -> dict:
        payload = {"action": action, "jobId": self.job_id, **body}
        if self.token:
            payload["lockToken"] = self.token
        last = "no response"
        for attempt in range(4):  # a few retries for network blips and 429/5xx only; never for 4xx
            try:
                res = self.http.post(self.url, json=payload, headers={"Authorization": f"Bearer {self.secret}"}, timeout=60)
            except requests.RequestException as e:
                last = f"network error: {type(e).__name__}"
                self.sleep(2 ** attempt)
                continue
            if res.status_code in RETRY_STATUS:
                last = f"HTTP {res.status_code}"
                self.sleep(2 ** attempt)
                continue
            try:
                data = res.json()
            except ValueError:
                raise ApiError(f"non-JSON answer (HTTP {res.status_code})", res.status_code)
            if res.status_code >= 400 or not data.get("ok"):
                raise ApiError(str(data.get("error", "request rejected"))[:200], res.status_code)
            return data
        raise ApiError(f"gave up after retries: {last}")

    def claim(self, job_id: str) -> dict:
        self.job_id = job_id
        data = self.call("claim")
        self.token = data["lockToken"]
        return data

    def heartbeat(self, pages_total: int) -> bool:
        """Returns True when the admin asked to cancel."""
        return bool(self.call("heartbeat", pagesTotal=pages_total).get("cancel"))

    def pages(self, pages: list[dict]) -> bool:
        return bool(self.call("pages", pages=pages).get("cancel"))

    def finish(self, ok: bool, pages_total: int, error: str = "", cancelled: bool = False, note: str = "") -> dict:
        body = {"ok": ok, "pagesTotal": pages_total, "error": error[:300], "cancelled": cancelled}
        if note:
            body["note"] = note[:300]  # engine summary shown to the admin (which engine read which pages, any fallback)
        return self.call("finish", **body)
