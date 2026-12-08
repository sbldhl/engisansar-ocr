"""Builds small test PDFs by hand. Kinds per page: 'text' (real text layer), 'scan' (image only, words drawn into the image), 'blank'."""
from __future__ import annotations

import io

TEXT = "Q1. Define watershed and explain its characteristics. [5 marks] Q2. State Bernoulli equation V = Q/A for flow."


def _scan_jpeg(label: str) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1500, 360), "white")
    ImageDraw.Draw(img).text((40, 120), label, fill="black", font=ImageFont.load_default(size=60))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def build_pdf(path: str, kinds: list[str]) -> None:
    objs: list[bytes] = []  # index i is object i+1
    page_ids = []
    font_id = 3 + 3 * len(kinds)  # reserved id for the shared font
    objs.append(b"")  # 1 catalog (filled later)
    objs.append(b"")  # 2 pages (filled later)
    for n, kind in enumerate(kinds, 1):
        base = 3 + 3 * (n - 1)  # page, content, image objects for this page
        page_ids.append(base)
        res = f"/Font << /F1 {font_id} 0 R >>"
        extra = b""
        if kind == "text":
            content = f"BT /F1 11 Tf 40 700 Td ({TEXT}) Tj ET".encode()
        elif kind == "scan":
            content = b"q 520 0 0 125 46 500 cm /Im0 Do Q"
            res += f" /XObject << /Im0 {base + 2} 0 R >>"
            jpeg = _scan_jpeg(f"Q{n}. Define watershed and explain it.")
            extra = b"<< /Type /XObject /Subtype /Image /Width 1500 /Height 360 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n" % len(jpeg) + jpeg + b"\nendstream"
        else:
            content = b""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {base + 1} 0 R /Resources << {res} >> >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        objs.append(extra or b"<< >>")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = ("<< /Type /Pages /Kids [" + " ".join(f"{i} 0 R" for i in page_ids) + f"] /Count {len(kinds)} >>").encode()
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    with open(path, "wb") as f:
        f.write(out)
