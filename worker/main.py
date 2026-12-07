"""One OCR job: claim -> download -> read pages (text layer first, OCR only where needed) -> post results -> finish."""
from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import time

import requests

from .api import Api, ApiError
from .extract import PageResult, math_hint, read_text_page, render_page
from . import engines as engines_mod

MAX_PDF_BYTES = 250 * 1024 * 1024
BATCH_PAGES = 5
JOB_RE = re.compile(r"^ocr_[A-Za-z0-9_-]{4,70}$")


def log(msg: str) -> None:
    print(f"[ocr] {msg}", flush=True)  # job ids and counts only; never a URL with a signature, never a secret


def download(url: str, expect_sha: str, dest: str) -> None:
    h = hashlib.sha256()
    size = 0
    with requests.get(url, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise RuntimeError("PDF is larger than the worker limit")
                h.update(chunk)
                f.write(chunk)
    if expect_sha and h.hexdigest() != expect_sha.lower():
        raise RuntimeError("Downloaded PDF does not match the recorded checksum")


def process(pdf_path: str, api: Api, max_pages: int, preference: str, dpi: int, make_engine=engines_mod.pick) -> int:
    """Returns the number of pages read, or -1 when the admin cancelled."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_path)
    try:
        total = min(len(pdf), max_pages)
        if len(pdf) > max_pages:
            log(f"PDF has {len(pdf)} pages; only the first {max_pages} are read")
        if api.heartbeat(total):
            return -1
        engine = None
        batch: list[dict] = []
        for i in range(total):
            n = i + 1
            page = pdf[i]
            try:
                res = read_text_page(page, n)
                if res is None:  # image-only page: OCR is needed
                    if engine is None:
                        engine = make_engine(preference)  # raises EngineUnavailable: the job fails honestly, no fake text
                    lines, mean, words, low = engine.read(render_page(page, dpi))
                    res = PageResult(n, "ocr" if lines else "none", engine.name, lines, mean, words, low, math_hint(lines, mean))
            finally:
                page.close()
            batch.append(res.as_payload())
            if len(batch) >= BATCH_PAGES or n == total:
                if api.pages(batch):
                    return -1
                batch = []
                log(f"{n}/{total} pages")
        return total
    finally:
        pdf.close()


def run(env=os.environ, api_factory=Api, make_engine=engines_mod.pick, fetch=download) -> int:
    job_id = env.get("JOB_ID", "")
    app_url = env.get("APP_URL", "")
    secret = env.get("OCR_WORKER_SECRET", "")
    if not JOB_RE.match(job_id) or not app_url or len(secret) < 24:
        log("missing or invalid JOB_ID / APP_URL / OCR_WORKER_SECRET")
        return 2
    api = api_factory(app_url, secret)
    started = time.time()
    try:
        claim = api.claim(job_id)
    except ApiError as e:
        log(f"could not claim job: {e}")  # already finished, cancelled, or locked by another run: nothing to undo
        return 0 if e.status == 409 else 1
    total = 0
    try:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "paper.pdf")
            fetch(claim["pdfUrl"], claim.get("sha256", ""), path)
            total = process(path, api, int(claim.get("maxPages", 100)), env.get("OCR_ENGINE", "auto"), int(env.get("OCR_DPI", "200")), make_engine)
        if total < 0:
            api.finish(False, 0, cancelled=True)
            log("cancelled by admin")
            return 0
        api.finish(True, total)
        log(f"done: {total} pages in {int(time.time() - started)}s")
        return 0
    except engines_mod.EngineUnavailable as e:
        msg = f"OCR engine unavailable: {e}"
    except Exception as e:  # noqa: BLE001 - report any failure to the app so the job is retried or marked failed visibly
        msg = f"{type(e).__name__}: {str(e)[:200]}"
    log(f"failed: {msg}")
    try:
        api.finish(False, total, error=msg)
    except ApiError:
        pass
    return 1


if __name__ == "__main__":
    sys.exit(run())
