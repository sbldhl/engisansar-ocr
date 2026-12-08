"""Real OCR smoke test. A dependency install proves nothing; this reads an actual image-only PDF through the real code path.

    python -m worker.smoke --engine auto|paddleocr|tesseract

- Builds a scanned-style PDF (an image, no text layer) with known words.
- Runs it through worker.main.process(): open PDF -> text layer check -> render -> engine -> page payload.
- Passes only when the page was read by OCR, by the engine that was asked for, and the known words were found.
- `auto` checks BOTH PaddleOCR and Tesseract, because auto promises a healthy primary and a working fallback.
- Exit code 1 and a plain message on failure. In GitHub Actions the message is also an error annotation.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import tempfile
import time

from . import engines as engines_mod
from .log import brief_error

LINES = ["Q1. Define watershed and explain it.", "Q2. State the Bernoulli equation.", "Q3. Define discharge in an open channel."]
EXPECTED = ["watershed", "bernoulli", "equation", "discharge", "channel"]
REQUIRED_MATCHES = 4  # of 5; one misread word on a synthetic page does not mean the engine is broken, a blank result does


def build_scanned_pdf(path: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1654, 2339), "white")  # A4 at 200 dpi
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=58)  # bundled with Pillow, no system font needed
    y = 220
    for line in LINES:
        draw.text((140, y), line, fill="black", font=font)
        y += 150
    img.save(path, "PDF", resolution=200.0)  # image only: no text layer, so the OCR path must run


class _Api:
    """Stands in for the app: collects page payloads, never asks to cancel."""

    def __init__(self):
        self.collected: list[dict] = []

    def heartbeat(self, total):
        return False

    def pages(self, batch):
        self.collected.extend(batch)
        return False


def words_found(lines: list[str]) -> list[str]:
    tokens = re.findall(r"[a-z]+", " ".join(lines).lower())
    found = []
    for w in EXPECTED:
        if any(difflib.SequenceMatcher(None, w, t).ratio() >= 0.8 for t in tokens):
            found.append(w)
    return found


def check_engine(name: str, dpi: int = 200) -> dict:
    from .main import process

    t0 = time.time()
    report = {"engine": name, "ok": False, "seconds": 0.0, "detail": ""}
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "scan.pdf")
        build_scanned_pdf(pdf)
        api = _Api()
        try:
            outcome = process(pdf, api, 5, name, dpi, make_engine=engines_mod.make_pool)
        except Exception as e:  # noqa: BLE001
            report["detail"] = brief_error(e)
            report["seconds"] = round(time.time() - t0, 1)
            return report
    report["seconds"] = round(time.time() - t0, 1)
    if outcome.engine_failed_pages or outcome.unreadable_pages:
        bad = (outcome.engine_failed_pages or outcome.unreadable_pages)[0]
        report["detail"] = f"page {bad[0]} failed: {bad[1]}"
        return report
    if len(api.collected) != 1:
        report["detail"] = f"expected 1 page result, got {len(api.collected)}"
        return report
    page = api.collected[0]
    report["pageEngine"], report["pageMethod"], report["meanConfidence"] = page["engine"], page["method"], page["meanConfidence"]
    if page["method"] != "ocr":
        report["detail"] = f"page was not read by OCR (method={page['method']})"
        return report
    if page["engine"] != name:
        report["detail"] = f"page was read by '{page['engine']}', not '{name}'"
        return report
    found = words_found(page["lines"])
    report["wordsFound"], report["text"] = found, page["lines"][:5]
    if len(found) < REQUIRED_MATCHES:
        report["detail"] = f"only {len(found)} of {len(EXPECTED)} known words were read"
        return report
    if not page["meanConfidence"] or page["meanConfidence"] <= 0:
        report["detail"] = "no confidence value was returned"
        return report
    report["ok"] = True
    report["detail"] = f"read {len(found)} of {len(EXPECTED)} known words"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EngiSansar OCR worker smoke test")
    ap.add_argument("--engine", default=os.environ.get("OCR_ENGINE", "auto") or "auto", choices=["auto", "paddleocr", "tesseract"])
    args = ap.parse_args(argv)
    targets = ["paddleocr", "tesseract"] if args.engine == "auto" else [args.engine]
    results = [check_engine(t) for t in targets]
    print(json.dumps({"requested": args.engine, "results": results}, indent=2, ensure_ascii=False))
    failed = [r for r in results if not r["ok"]]
    for r in failed:
        msg = f"OCR smoke test FAILED for {r['engine']}: {r['detail']}"
        print(f"::error title=OCR smoke test::{msg}" if os.environ.get("GITHUB_ACTIONS") else msg, file=sys.stderr)
    if failed:
        if args.engine == "auto" and any(r["engine"] == "paddleocr" for r in failed):
            print("OCR_ENGINE=auto needs a healthy PaddleOCR. To run on Tesseract only, set the repository variable OCR_ENGINE=tesseract on purpose.", file=sys.stderr)
        return 1
    print("OCR smoke test passed: " + ", ".join(f"{r['engine']} ({r['detail']}, {r['seconds']}s)" for r in results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
