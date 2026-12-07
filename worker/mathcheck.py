"""Flags uncertain mathematics in OCR lines. Standard library only.

This module NEVER changes text. It reads the lines the OCR produced and says which ones look damaged, and why, so the app
can keep the original text and page reference and ask a person to look at ONLY that line. It does not repair, guess or
reconstruct an equation, and it does not touch numbers or units.
"""
from __future__ import annotations

import re

MATH_CHARS = re.compile(r"[∫∑∏√∂∆∇≈≠≤≥±×÷°αβγδεθλμπρσφωΩΔΣ=^]|\\frac|_\{|\b\d+\s*/\s*\d+\b")
EQUATION = re.compile(r"[A-Za-z0-9)\]]\s*=\s*[-\d(A-Za-z]")
# a number that has a digit on one side and a look-alike letter on the other: l0, O5, 1O, I2
LOOKALIKE = re.compile(r"(?<![A-Za-z])(?:[0-9][lIO]|[lIO][0-9])(?![A-Za-z])")
SPLIT_DECIMAL = re.compile(r"\d\s+[.,]\s*\d|\d[.,]\s+\d")
OPEN, CLOSE = "([{", ")]}"
LOW_CONFIDENCE = 75.0
TRAILING_OPERATOR = re.compile(r"[=+\-×÷*/^_]\s*$")
EMPTY_SCRIPT = re.compile(r"[\^_](?=\s|$)")


def looks_mathematical(line: str) -> bool:
    return bool(MATH_CHARS.search(line) or EQUATION.search(line))


def _unbalanced(line: str) -> bool:
    stack: list[str] = []
    for ch in line:
        if ch in OPEN:
            stack.append(ch)
        elif ch in CLOSE:
            if not stack or OPEN.index(stack.pop()) != CLOSE.index(ch):
                return True
    return bool(stack)


def reasons_for(line: str, page_confidence: float | None = None) -> list[str]:
    """Plain-language reasons this line may be damaged. Empty when nothing looks wrong (not a promise that it is right)."""
    if not looks_mathematical(line):
        return []
    out: list[str] = []
    if "�" in line:
        out.append("contains an unreadable character")
    if _unbalanced(line):
        out.append("brackets do not match")
    if TRAILING_OPERATOR.search(line):
        out.append("ends with an operator: the rest of the expression may be missing")
    if re.match(r"\s*[=+×÷*/^]", line):
        out.append("starts with an operator: the left side may be missing")
    if EMPTY_SCRIPT.search(line):
        out.append("a superscript or subscript has no content")
    if LOOKALIKE.search(line):
        out.append("a number may contain a look-alike letter (l, I or O)")
    if SPLIT_DECIMAL.search(line):
        out.append("a decimal point may be split from its number")
    if page_confidence is not None and page_confidence < LOW_CONFIDENCE:
        out.append("the OCR was not confident on this page")
    return out


def find_math_flags(lines: list[str], page_confidence: float | None = None) -> list[dict]:
    """One entry per uncertain mathematical line: {line, text, reasons}. `text` is the ORIGINAL line, unchanged."""
    flags = []
    for i, line in enumerate(lines):
        reasons = reasons_for(line, page_confidence)
        if reasons:
            flags.append({"line": i, "text": line, "reasons": reasons})
    return flags
