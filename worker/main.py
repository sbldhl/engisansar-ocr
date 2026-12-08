"""One OCR job: claim -> download -> read pages (text layer first, OCR only where needed) -> post results -> finish."""
from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import time

import requests

from . import engines as engines_mod
from .api import Api, ApiError
from .extract import PageResult, RenderError, math_hint, read_text_page, render_page
from .log import brief_error, log, register_secret

MAX_PDF_BYTES = 250 * 1024 * 1024
BATCH_PAGES = 5
HEARTBEAT_EVERY_SECONDS = 60  # the app's lease is 180 s; slow CPU pages must not let it lapse
JOB_RE = re.compile(r"^ocr_[A-Za-z0-9_-]{4,70}$")


def download(url: str, expect_sha: str, dest: str) -> None:
    h = hashlib.sha256()
    size = 0
    t0 = time.time()
    log("download_start")  # never the URL: it carries a signature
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
    log("download_done", bytes=size, seconds=round(time.time() - t0, 1))


class JobOutcome:
    def __init__(self):
        self.total = 0
        self.cancelled = False
        self.engine_failed_pages: list[tuple[int, str]] = []  # the engine broke: the job is reported as failed so it can be retried
        self.unreadable_pages: list[tuple[int, str]] = []  # the page itself is broken: stored as "none", the job can still complete
        self.note = ""


def process(pdf_path, api, max_pages, preference, dpi, make_engine=engines_mod.make_pool, skip_pages=frozenset(), clock=time.monotonic) -> JobOutcome:
    """Reads every page. A failing page never stops the others. Pages already stored by an earlier attempt are skipped."""
    import pypdfium2 as pdfium

    out = JobOutcome()
    try:
        pdf = pdfium.PdfDocument(pdf_path)
    except Exception as e:  # corrupt or encrypted file: nothing can be read, say so plainly
        raise RuntimeError(f"PDF cannot be opened ({brief_error(e)})") from e
    pool = None
    try:
        total = min(len(pdf), max_pages)
        out.total = total
        if total < 1:
            raise RuntimeError("PDF has no pages")
        if len(pdf) > max_pages:
            log("pages_capped", pages=len(pdf), read=max_pages)
        if api.heartbeat(total):
            out.cancelled = True
            return out
        last_contact = clock()
        batch: list[dict] = []
        for i in range(total):
            n = i + 1
            if n in skip_pages:
                continue
            res = None
            page = None
            try:
                page = pdf[i]
                res = read_text_page(page, n)
                if res is None:  # image-only page: OCR is needed
                    if pool is None:
                        pool = make_engine(preference)  # EngineUnavailable here fails the job honestly: no fake text
                    image = render_page(page, dpi)
                    log("page_rendered", page=n, width=image.width, height=image.height)
                    reading = pool.read(image, n)
                    res = PageResult(n, "ocr" if reading.lines else "none", reading.engine, reading.lines, reading.mean_confidence, reading.words, reading.low_words, math_hint(reading.lines, reading.mean_confidence))
                else:
                    log("page_text", page=n, lines=len(res.lines))
            except engines_mod.EngineUnavailable:
                raise
            except engines_mod.EngineInferenceError as e:
                msg = brief_error(e)
                out.engine_failed_pages.append((n, msg))
                log("page_failed", page=n, kind="engine", error=msg)
                res = PageResult(n, "none", preference if preference != "auto" else "paddleocr", [], None, 0, 0, False, error=msg)
            except Exception as e:  # noqa: BLE001 - render failures and anything unexpected on one page
                msg = brief_error(e)
                out.unreadable_pages.append((n, msg))
                log("page_failed", page=n, kind="page", error=msg)
                res = PageResult(n, "none", "", [], None, 0, 0, False, error=msg)
            finally:
                if page is not None:
                    page.close()
            batch.append(res.as_payload())
            send = len(batch) >= BATCH_PAGES or n == total
            if not send and clock() - last_contact > HEARTBEAT_EVERY_SECONDS:
                if api.heartbeat(total):
                    out.cancelled = True
                    return out
                last_contact = clock()
            if send:
                if api.pages(batch):
                    out.cancelled = True
                    return out
                batch = []
                last_contact = clock()
                log("progress", page=n, total=total)
        if batch:  # trailing pages when the last page numbers were skipped
            if api.pages(batch):
                out.cancelled = True
                return out
        parts = []
        if pool is not None:
            parts.append(pool.summary())
        if out.unreadable_pages:
            parts.append("unreadable page(s) " + ",".join(str(p) for p, _ in out.unreadable_pages[:20]) + f": {out.unreadable_pages[0][1][:100]}")
        out.note = "; ".join(p for p in parts if p)[:290]
        return out
    finally:
        pdf.close()


def run(env=os.environ, api_factory=Api, make_engine=engines_mod.make_pool, fetch=download) -> int:
    job_id = env.get("JOB_ID", "")
    app_url = env.get("APP_URL", "")
    secret = env.get("OCR_WORKER_SECRET", "")
    register_secret(secret)
    preference = env.get("OCR_ENGINE", "auto") or "auto"
    log("worker_init", job=job_id, engine=preference, python=sys.version.split()[0])
    if not JOB_RE.match(job_id) or not app_url or len(secret) < 24:
        log("config_invalid", problem="missing or invalid JOB_ID / APP_URL / OCR_WORKER_SECRET")
        return 2
    api = api_factory(app_url, secret)
    started = time.time()
    try:
        claim = api.claim(job_id)
    except ApiError as e:
        log("claim_refused", status=e.status, error=str(e))  # finished, cancelled or locked by another run: nothing to undo
        return 0 if e.status == 409 else 1
    log("job_claimed", job=job_id)
    done_pages = frozenset(int(p) for p in claim.get("donePages", []) if isinstance(p, int) and p > 0)
    if done_pages:
        log("resume", already_stored=len(done_pages))
    outcome = JobOutcome()
    try:
        with tempfile.TemporaryDirectory() as d:  # removed on exit, also when an exception passes through
            path = os.path.join(d, "paper.pdf")
            fetch(claim["pdfUrl"], claim.get("sha256", ""), path)
            outcome = process(path, api, int(claim.get("maxPages", 100)), preference, int(env.get("OCR_DPI", "200")), make_engine, skip_pages=done_pages)
        if outcome.cancelled:
            api.finish(False, 0, cancelled=True)
            log("job_cancelled", job=job_id)
            return 0
        if outcome.engine_failed_pages:
            pages = ",".join(str(p) for p, _ in outcome.engine_failed_pages[:20])
            msg = f"OCR engine failed on page(s) {pages}: {outcome.engine_failed_pages[0][1]}"
            log("job_failed", job=job_id, error=msg, pages_ok_kept=True)
            _finish(api, False, outcome.total, msg)
            return 1
        _finish(api, True, outcome.total, "", outcome.note)
        log("job_done", job=job_id, pages=outcome.total, seconds=int(time.time() - started), note=outcome.note)
        return 0
    except engines_mod.EngineUnavailable as e:
        msg = f"OCR engine unavailable: {e}"
    except Exception as e:  # noqa: BLE001 - report any failure to the app so the job is retried or marked failed visibly
        msg = brief_error(e)
    log("job_failed", job=job_id, error=msg)
    _finish(api, False, outcome.total, msg)
    return 1


def _finish(api, ok: bool, total: int, error: str = "", note: str = "") -> None:
    try:
        if note:
            api.finish(ok, total, error=error, note=note)
        else:
            api.finish(ok, total, error=error)
    except ApiError as e:
        log("finish_rejected", status=e.status, error=str(e))


if __name__ == "__main__":
    sys.exit(run())
