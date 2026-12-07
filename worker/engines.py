"""OCR engines. Each returns (lines, mean_confidence 0..100, words, low_words). The engine used is recorded per page."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

from .extract import group_boxes

LOW_CONF = 60.0


class EngineUnavailable(Exception):
    pass


def _summarise(grouped):
    confs = [c for _, cs in grouped for c in cs]
    lines = [t for t, _ in grouped if t.strip()]
    words = len(confs)
    mean = round(sum(confs) / words, 1) if words else 0.0
    return lines, mean, words, sum(1 for c in confs if c < LOW_CONF)


class PaddleEngine:
    name = "paddleocr"

    def __init__(self):
        try:
            from paddleocr import PaddleOCR  # imported lazily: only needed when a page is a scan
        except Exception as e:  # ImportError or a broken native library
            raise EngineUnavailable(f"PaddleOCR is not installed ({type(e).__name__})")
        # Orientation/unwarping models are off: past papers are scanned flat, and each extra model is more download and RAM.
        try:
            self.ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, lang="en")
            self.api = 3
        except TypeError:
            self.ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
            self.api = 2

    def read(self, image):
        import numpy as np

        arr = np.asarray(image)
        items = []
        if self.api == 3:
            for res in self.ocr.predict(arr):
                data = res.json["res"] if hasattr(res, "json") else res
                texts, scores, polys = data.get("rec_texts", []), data.get("rec_scores", []), data.get("rec_polys") or data.get("dt_polys") or []
                for t, s, poly in zip(texts, scores, polys):
                    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                    items.append((min(xs), min(ys), max(xs), max(ys), str(t), float(s) * 100))
        else:
            for page in self.ocr.ocr(arr, cls=False) or []:
                for box, (t, s) in page or []:
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    items.append((min(xs), min(ys), max(xs), max(ys), str(t), float(s) * 100))
        return _summarise(group_boxes(items))


class TesseractEngine:
    name = "tesseract"

    def __init__(self):
        if not shutil.which("tesseract"):
            raise EngineUnavailable("tesseract is not installed")

    def read(self, image):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "page.png")
            image.save(path)
            out = subprocess.run(["tesseract", path, "stdout", "--psm", "4", "-l", "eng", "tsv"], capture_output=True, text=True, timeout=240, check=True).stdout
        items = []
        for row in out.splitlines()[1:]:
            c = row.split("\t")
            if len(c) < 12 or c[0] != "5":
                continue
            text, conf = c[11].strip(), float(c[10])
            if text and conf >= 0:
                l, t, w, h = (float(x) for x in c[6:10])
                items.append((l, t, l + w, t + h, text, conf))
        return _summarise(group_boxes(items))


def pick(preference: str):
    """auto: PaddleOCR, else Tesseract. A named engine never falls back silently to a different one."""
    order = {"auto": [PaddleEngine, TesseractEngine], "paddleocr": [PaddleEngine], "tesseract": [TesseractEngine]}.get(preference)
    if order is None:
        raise EngineUnavailable(f"unknown OCR_ENGINE '{preference}'")
    errors = []
    for cls in order:
        try:
            return cls()
        except EngineUnavailable as e:
            errors.append(str(e))
    raise EngineUnavailable("; ".join(errors))
