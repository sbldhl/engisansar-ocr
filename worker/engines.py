"""OCR engines and the engine pool.

Engines: PaddleOCR (primary) and Tesseract (fallback). The pool decides which engine reads each page and records it.

Rules the pool enforces:
- OCR_ENGINE=tesseract      -> Tesseract only.
- OCR_ENGINE=paddleocr      -> PaddleOCR only. If it fails, the failure is reported. Tesseract is never used silently.
- OCR_ENGINE=auto (default) -> PaddleOCR first. If it cannot start, or fails on a page, Tesseract reads that page and the
                               reading says so (fallback_from + primary_error). After PRIMARY_FAILURE_LIMIT failures in a row,
                               PaddleOCR is switched off for the rest of the job so a broken runtime does not waste minutes per page.
- Each engine is created once per job, never once per page.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from .extract import group_boxes
from .log import brief_error, log

LOW_CONF = 60.0
PRIMARY_FAILURE_LIMIT = 3

# Pinned so the downloaded models never change under us. Names match PaddleOCR 3.8.0 (see requirements-ocr.txt).
PADDLE_DET_MODEL = "PP-OCRv6_medium_det"
PADDLE_REC_MODEL = "PP-OCRv6_medium_rec"


class EngineError(Exception):
    """Base class."""


class EngineUnavailable(EngineError):
    """The engine cannot start at all (not installed, broken native library, models not downloadable)."""


class EngineInferenceError(EngineError):
    """The engine started but failed while reading one page."""


def _summarise(grouped):
    confs = [c for _, cs in grouped for c in cs]
    lines = [t for t, _ in grouped if t.strip()]
    words = len(confs)
    mean = round(sum(confs) / words, 1) if words else 0.0
    return lines, mean, words, sum(1 for c in confs if c < LOW_CONF)


@dataclass
class Reading:
    lines: list
    mean_confidence: float
    words: int
    low_words: int
    engine: str
    fallback_from: str | None = None
    primary_error: str | None = None


class PaddleEngine:
    name = "paddleocr"

    def __init__(self):
        t0 = time.time()
        try:
            from paddleocr import PaddleOCR  # lazy: only needed when a page is a scan
        except Exception as e:  # ImportError or a broken native library
            raise EngineUnavailable(f"PaddleOCR is not installed or cannot be imported ({brief_error(e)})") from e
        log("paddle_loading", det=PADDLE_DET_MODEL, rec=PADDLE_REC_MODEL)
        try:
            self.ocr = PaddleOCR(
                text_detection_model_name=PADDLE_DET_MODEL,
                text_recognition_model_name=PADDLE_REC_MODEL,
                use_doc_orientation_classify=False,  # past papers are scanned flat; each extra model is more download and RAM
                use_doc_unwarping=False,
                use_textline_orientation=False,
                # oneDNN (MKLDNN) is OFF on purpose. On paddlepaddle 3.3.1 the oneDNN executor raises
                # "ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]"
                # for models that contain an interpolate op. Plain CPU kernels work. See ocr-worker/README.md.
                enable_mkldnn=False,
                cpu_threads=max(1, os.cpu_count() or 1),
            )
        except Exception as e:
            raise EngineUnavailable(f"PaddleOCR could not load its models ({brief_error(e)})") from e
        log("paddle_loaded", seconds=round(time.time() - t0, 1))

    def read(self, image):
        import numpy as np

        try:
            arr = np.asarray(image)
            items = []
            for res in self.ocr.predict(arr):
                data = res.json["res"] if hasattr(res, "json") else res
                texts = list(data.get("rec_texts", []))
                scores = list(data.get("rec_scores", []))
                polys = data.get("rec_polys")
                if polys is None or len(polys) == 0:
                    polys = data.get("dt_polys")
                polys = [] if polys is None else list(polys)
                for t, s, poly in zip(texts, scores, polys):
                    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
                    items.append((min(xs), min(ys), max(xs), max(ys), str(t), float(s) * 100))
            return _summarise(group_boxes(items))
        except Exception as e:
            raise EngineInferenceError(f"PaddleOCR inference failed ({brief_error(e)})") from e


class TesseractEngine:
    name = "tesseract"

    def __init__(self):
        if not shutil.which("tesseract"):
            raise EngineUnavailable("tesseract is not installed")

    def read(self, image):
        try:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "page.png")
                image.save(path)
                out = subprocess.run(
                    ["tesseract", path, "stdout", "--psm", "4", "-l", "eng", "tsv"],
                    capture_output=True, text=True, timeout=240, check=True,
                ).stdout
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
        except Exception as e:
            raise EngineInferenceError(f"Tesseract failed ({brief_error(e)})") from e


ENGINE_CLASSES = {"paddleocr": PaddleEngine, "tesseract": TesseractEngine}


@dataclass
class PoolStats:
    pages_by_engine: dict = field(default_factory=dict)
    fallback_pages: list = field(default_factory=list)  # [(page, reason)]
    primary_disabled: str | None = None


class EnginePool:
    """Chooses an engine per page. `factories` can be replaced in tests."""

    def __init__(self, preference: str, factories: dict | None = None):
        modes = {"auto": ["paddleocr", "tesseract"], "paddleocr": ["paddleocr"], "tesseract": ["tesseract"]}
        if preference not in modes:
            raise EngineUnavailable(f"unknown OCR_ENGINE '{preference}' (use auto, paddleocr or tesseract)")
        self.preference = preference
        self.order = modes[preference]
        self.factories = factories or ENGINE_CLASSES
        self._instances: dict = {}
        self._init_errors: dict = {}
        self._primary_streak = 0
        self.stats = PoolStats()
        log("engine_selected", preference=preference, order=self.order)

    def _get(self, name: str):
        """Create the engine once. A failed start is remembered, not retried for every page."""
        if name in self._instances:
            return self._instances[name]
        if name in self._init_errors:
            raise EngineUnavailable(self._init_errors[name])
        try:
            inst = self.factories[name]()
        except EngineUnavailable as e:
            self._init_errors[name] = str(e)
            log("engine_unavailable", engine=name, error=str(e))
            raise
        self._instances[name] = inst
        return inst

    def preload(self) -> None:
        """Start the first usable engine now, so a job with scans fails (or falls back) before any page work."""
        errors = []
        for name in self.order:
            try:
                self._get(name)
                return
            except EngineUnavailable as e:
                errors.append(str(e))
        raise EngineUnavailable("; ".join(errors))

    def read(self, image, page: int = 0) -> Reading:
        primary = self.order[0]
        strict = len(self.order) == 1
        errors: list[str] = []
        for idx, name in enumerate(self.order):
            if name == primary and self.stats.primary_disabled and not strict:
                errors.append(self.stats.primary_disabled)
                continue
            try:
                eng = self._get(name)
            except EngineUnavailable as e:
                errors.append(str(e))
                if strict or idx == len(self.order) - 1:
                    raise EngineUnavailable("; ".join(errors)) from e
                continue
            t0 = time.time()
            try:
                lines, mean, words, low = eng.read(image)
            except EngineInferenceError as e:
                errors.append(str(e))
                log("page_inference_failed", page=page, engine=name, error=str(e))
                if name == primary:
                    self._primary_streak += 1
                    if not strict and self._primary_streak >= PRIMARY_FAILURE_LIMIT:
                        self.stats.primary_disabled = f"{primary} switched off after {self._primary_streak} failed pages in a row ({str(e)[:120]})"
                        log("fallback_activated", engine=primary, reason=self.stats.primary_disabled)
                if strict or idx == len(self.order) - 1:
                    raise EngineInferenceError("; ".join(errors)) from e
                continue
            if name == primary:
                self._primary_streak = 0
            used_fallback = name != primary
            reason = "; ".join(errors) if used_fallback else None
            self.stats.pages_by_engine[name] = self.stats.pages_by_engine.get(name, 0) + 1
            if used_fallback:
                self.stats.fallback_pages.append((page, reason))
                log("page_fallback", page=page, engine=name, fallback_from=primary, reason=reason)
            log("page_ocr", page=page, engine=name, ms=int((time.time() - t0) * 1000), lines=len(lines), mean_confidence=mean)
            return Reading(lines, mean, words, low, name, primary if used_fallback else None, reason)
        raise EngineUnavailable("; ".join(errors) or "no engine available")

    def summary(self) -> str:
        parts = [f"{n}: {c} page{'s' if c != 1 else ''}" for n, c in sorted(self.stats.pages_by_engine.items())]
        text = ", ".join(parts)
        if self.stats.fallback_pages:
            pages = ",".join(str(p) for p, _ in self.stats.fallback_pages[:20])
            text += f"; fallback used on page(s) {pages} because {self.stats.fallback_pages[0][1][:140]}"
        if self.stats.primary_disabled:
            text += f"; {self.stats.primary_disabled[:140]}"
        return text[:290]


def make_pool(preference: str) -> EnginePool:
    pool = EnginePool(preference)
    pool.preload()
    return pool
