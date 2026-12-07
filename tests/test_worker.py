import os
import shutil
import tempfile
import unittest

from worker import engines as engines_mod
from worker.api import Api, ApiError
from worker.extract import clean_lines, group_boxes, has_text_layer, math_hint, read_text_page
from worker.main import process, run


def build_pdf(path: str) -> None:
    """Two pages: page 1 has a real text layer, page 2 is empty (stands in for an image-only scan)."""
    text = "Q1. Define watershed and explain its characteristics. [5 marks] Q2. State Bernoulli equation V = Q/A for flow."
    stream = f"BT /F1 11 Tf 40 700 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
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


class FakeApi:
    def __init__(self, cancel_on_pages=False):
        self.heartbeats, self.batches, self.finished, self.cancel_on_pages = [], [], None, cancel_on_pages
        self.token = "tok"

    def claim(self, job_id):
        return {"lockToken": "tok", "pdfUrl": "https://example.invalid/x", "sha256": "", "maxPages": 100}

    def heartbeat(self, n):
        self.heartbeats.append(n)
        return False

    def pages(self, batch):
        self.batches.append(batch)
        return self.cancel_on_pages

    def finish(self, ok, total, error="", cancelled=False):
        self.finished = {"ok": ok, "total": total, "error": error, "cancelled": cancelled}


class FakeEngine:
    name = "fake-ocr"

    def read(self, image):
        return (["Q3. Find V = Q/A for a pipe"], 71.0, 7, 2)


class Extract(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.pdf = os.path.join(self.dir, "p.pdf")
        build_pdf(self.pdf)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_text_layer_is_used_and_empty_page_is_not(self):
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(self.pdf)
        p1, p2 = pdf[0], pdf[1]
        r1, r2 = read_text_page(p1, 1), read_text_page(p2, 2)
        self.assertEqual(r1.method, "text")
        self.assertEqual(r1.engine, "pdf-text")
        self.assertIn("watershed", " ".join(r1.lines))
        self.assertIsNone(r1.mean_confidence)
        self.assertTrue(r1.math_hint)  # "V = Q/A"
        self.assertIsNone(r2, "a page with no text layer must go to OCR")

    def test_process_ocr_only_where_needed_and_batches(self):
        api = FakeApi()
        made = []
        total = process(self.pdf, api, 100, "auto", 72, make_engine=lambda pref: (made.append(pref), FakeEngine())[1])
        self.assertEqual(total, 2)
        self.assertEqual(api.heartbeats, [2])
        sent = [p for b in api.batches for p in b]
        self.assertEqual([(p["page"], p["method"], p["engine"]) for p in sent], [(1, "text", "pdf-text"), (2, "ocr", "fake-ocr")])
        self.assertEqual(made, ["auto"], "the engine is created once, and only because page 2 needed it")
        self.assertEqual(sent[1]["meanConfidence"], 71.0)

    def test_text_only_pdf_never_loads_an_engine(self):
        # drop page 2 by capping pages at 1
        api = FakeApi()
        def boom(_):
            raise AssertionError("engine must not load for a digital page")
        self.assertEqual(process(self.pdf, api, 1, "auto", 72, make_engine=boom), 1)

    def test_cancel_stops_the_job(self):
        api = FakeApi(cancel_on_pages=True)
        self.assertEqual(process(self.pdf, api, 100, "auto", 72, make_engine=lambda _: FakeEngine()), -1)

    def test_run_full_flow_and_failure_reporting(self):
        env = {"JOB_ID": "ocr_abc123", "APP_URL": "https://app.example", "OCR_WORKER_SECRET": "s" * 30}
        fake = FakeApi()
        copy = lambda url, sha, dest: shutil.copy(self.pdf, dest)
        self.assertEqual(run(env, api_factory=lambda *_: fake, make_engine=lambda _: FakeEngine(), fetch=copy), 0)
        self.assertEqual(fake.finished, {"ok": True, "total": 2, "error": "", "cancelled": False})
        bad = FakeApi()
        def unavailable(_):
            raise engines_mod.EngineUnavailable("PaddleOCR is not installed (ImportError)")
        self.assertEqual(run(env, api_factory=lambda *_: bad, make_engine=unavailable, fetch=copy), 1)
        self.assertFalse(bad.finished["ok"])
        self.assertIn("OCR engine unavailable", bad.finished["error"])
        self.assertEqual(run({"JOB_ID": "../etc", "APP_URL": "x", "OCR_WORKER_SECRET": "s" * 30}), 2)

    def test_helpers(self):
        self.assertEqual(clean_lines("a  b\r\n\n c "), ["a b", "c"])
        self.assertFalse(has_text_layer(["12 ..", "--"]))
        self.assertFalse(math_hint(["Define watershed and describe it."]))
        self.assertTrue(math_hint(["plain words only"], mean_confidence=60))
        lines = group_boxes([(100, 50, 140, 70, "world", 90), (10, 52, 60, 72, "hello", 80), (10, 120, 50, 140, "next", 99)])
        self.assertEqual([t for t, _ in lines], ["hello world", "next"])


class FakeResp:
    def __init__(self, status, data):
        self.status_code, self._d = status, data

    def json(self):
        if self._d is None:
            raise ValueError("no json")
        return self._d


class FakeSession:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, headers))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


class ApiClient(unittest.TestCase):
    def test_retries_server_errors_but_not_client_errors(self):
        s = FakeSession([FakeResp(503, {}), FakeResp(200, {"ok": True, "lockToken": "T"})])
        api = Api("https://app.example/", "x" * 30, session=s, sleep=lambda _: None)
        self.assertEqual(api.claim("ocr_1")["lockToken"], "T")
        self.assertEqual(len(s.calls), 2)
        self.assertEqual(s.calls[0][0], "https://app.example/api/ocr/worker")
        self.assertEqual(s.calls[0][2]["Authorization"], "Bearer " + "x" * 30)
        s2 = FakeSession([FakeResp(409, {"ok": False, "error": "locked"})])
        with self.assertRaises(ApiError) as cm:
            Api("https://app.example", "x" * 30, session=s2, sleep=lambda _: None).claim("ocr_1")
        self.assertEqual((cm.exception.status, len(s2.calls)), (409, 1))

    def test_token_is_sent_after_claim_and_https_is_required(self):
        s = FakeSession([FakeResp(200, {"ok": True, "lockToken": "T"}), FakeResp(200, {"ok": True, "cancel": True})])
        api = Api("https://a.example", "x" * 30, session=s, sleep=lambda _: None)
        api.claim("ocr_1")
        self.assertTrue(api.heartbeat(3))
        self.assertEqual(s.calls[1][1]["lockToken"], "T")
        with self.assertRaises(ValueError):
            Api("http://a.example", "x" * 30)

    def test_gives_up_after_retries(self):
        s = FakeSession([FakeResp(502, {})] * 4)
        with self.assertRaises(ApiError):
            Api("https://a.example", "x" * 30, session=s, sleep=lambda _: None).call("heartbeat")


if __name__ == "__main__":
    unittest.main()
