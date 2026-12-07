"""Page reading. Cheapest method first: the PDF's own text layer; OCR only for pages that have none."""
from __future__ import annotations

import re
from dataclasses import dataclass

MIN_TEXT_CHARS = 40  # a page with fewer readable characters than this is treated as an image page
MATH_RE = re.compile(r"[∫∑∏√∂∆∇≈≠≤≥±×÷°αβγδεθλμπρσφωΩΔΣ]|\\frac|\^|_\{|\b\d+\s*/\s*\d+\b")
EQ_RE = re.compile(r"[A-Za-z0-9)\]]\s*=\s*[-\d(A-Za-z]")


@dataclass
class PageResult:
    page: int
    method: str  # "text" | "ocr" | "none"
    engine: str
    lines: list[str]
    mean_confidence: float | None
    words: int
    low_words: int
    math_hint: bool

    def as_payload(self) -> dict:
        return {
            "page": self.page, "method": self.method, "engine": self.engine, "lines": self.lines,
            "meanConfidence": self.mean_confidence, "words": self.words, "lowWords": self.low_words, "mathHint": self.math_hint,
        }


def clean_lines(text: str) -> list[str]:
    out = []
    for raw in text.replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", raw).strip()
        if line:
            out.append(line)
    return out


def has_text_layer(lines: list[str]) -> bool:
    joined = "".join(lines)
    readable = sum(1 for c in joined if c.isalnum())
    return len(joined) >= MIN_TEXT_CHARS and readable / max(1, len(joined)) >= 0.5


def math_hint(lines: list[str], mean_confidence: float | None = None) -> bool:
    """True when the page probably holds equations. The app then keeps those questions for admin review against the page image."""
    text = "\n".join(lines)
    if MATH_RE.search(text) or len(EQ_RE.findall(text)) >= 1:
        return True
    return mean_confidence is not None and mean_confidence < 75


def read_text_page(pdf_page, number: int) -> PageResult | None:
    textpage = pdf_page.get_textpage()
    try:
        lines = clean_lines(textpage.get_text_range())
    finally:
        textpage.close()
    if not has_text_layer(lines):
        return None
    words = sum(len(l.split()) for l in lines)
    return PageResult(number, "text", "pdf-text", lines, None, words, 0, math_hint(lines))


def render_page(pdf_page, dpi: int = 200):
    return pdf_page.render(scale=dpi / 72).to_pil().convert("RGB")


def group_boxes(items: list[tuple[float, float, float, float, str, float]]) -> list[tuple[str, list[float]]]:
    """items: (left, top, right, bottom, text, confidence 0..100). Returns reading-order lines with their word confidences."""
    items = sorted(items, key=lambda i: ((i[1] + i[3]) / 2, i[0]))
    lines: list[list[tuple[float, float, float, float, str, float]]] = []
    for it in items:
        cy, h = (it[1] + it[3]) / 2, max(1.0, it[3] - it[1])
        if lines:
            prev = lines[-1]
            pcy = sum((p[1] + p[3]) / 2 for p in prev) / len(prev)
            if abs(cy - pcy) <= 0.6 * h:
                prev.append(it)
                continue
        lines.append([it])
    out = []
    for ln in lines:
        ln.sort(key=lambda i: i[0])
        out.append((" ".join(i[4] for i in ln), [i[5] for i in ln]))
    return out
