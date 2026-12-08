import contextlib

import numpy  # noqa: F401  (imported first so patching sys.modules in tests cannot make numpy load twice)
import io
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

from tests.pdfs import build_pdf
from worker import engines as E
from worker import log as logmod
from worker.api import Api, ApiError
from worker.extract import MAX_RENDER_PIXELS, RenderError, clean_lines, group_boxes, has_text_layer, math_hint, read_text_page, render_scale
from worker.main import process, run

HAS_TESSERACT = shutil.which("tesseract") is not None
ENV = {"JOB_ID": "ocr_abc123", "APP_URL": "https://app.example", "OCR_WORKER_SECRET": "s" * 30}


class FakeApi:
    def __init__(self, cancel_on_pages=False, done_pages=()):
        self.heartbeats, self.batches, self.finished, self.cancel_on_pages = [], [], None, cancel_on_pages
        self.done_pages = list(done_pages)

    def claim(self, job_id):
        return {"lockToken": "tok", "pdfUrl": "https://example.invalid/x?X-Signature=SECRETSIG", "sha256": "", "maxPages": 100, "donePages": self.done_pages}

    def heartbeat(self, n):
        self.heartbeats.append(n)
        return False

    def pages(self, batch):
        self.batches.append(batch)
        return self.cancel_on_pages

    def finish(self, ok, total, error="", cancelled=False, note=""):
        self.finished = {"ok": ok, "total": total, "error": error, "cancelled": cancelled, "note": note}

    @property
    def sent(self):
        return [p for b in self.batches for p in b]


class FakePaddle:
    """Stands in for a PaddleOCR object (v3 API): predict(array) -> results with .json['res']."""

    calls = 0

    def __init__(self, **kwargs):
        FakePaddle.kwargs = kwargs

    def predict(self, arr):
        FakePaddle.calls += 1
        res = types.SimpleNamespace(json={"res": {"rec_texts": ["Q1. Define watershed", "second"], "rec_scores": [0.98, 0.9],
                                                  "rec_polys": [[[10, 10], [200, 10], [200, 40], [10, 40]], [[10, 60], [100, 60], [100, 90], [10, 90]]]}})
        return [res]


def install_fake_paddleocr(cls=FakePaddle):
    mod = types.ModuleType("paddleocr")
    mod.PaddleOCR = cls
    return mock.patch.dict(sys.modules, {"paddleocr": mod})


class OkEngine:
    def __init__(self, name):
        self.name = name

    def read(self, image):
        return (["Q1 text from " + self.name], 88.0, 4, 0)


class BrokenEngine:
    name = "paddleocr"

    def __init__(self, fail_pages=None):
        self.n = 0
        self.fail_pages = fail_pages

    def read(self, image):
        self.n += 1
        if self.fail_pages is None or self.n in self.fail_pages:
            raise E.EngineInferenceError("PaddleOCR inference failed (NotImplementedError: (Unimplemented) ConvertPirAttribute2RuntimeAttribute not support)")
        return (["ok from paddle"], 90.0, 3, 0)


def pool_of(preference, paddle=None, tess=None, counter=None):
    def mk_paddle():
        if counter is not None:
            counter.append("paddleocr")
        if isinstance(paddle, Exception):
            raise paddle
        return paddle or OkEngine("paddleocr")

    def mk_tess():
        if counter is not None:
            counter.append("tesseract")
        if isinstance(tess, Exception):
            raise tess
        return tess or OkEngine("tesseract")

    return E.EnginePool(preference, factories={"paddleocr": mk_paddle, "tesseract": mk_tess})


IMG = Image.new("RGB", (50, 50), "white")


class PaddleEngineTests(unittest.TestCase):
    def test_initialisation_uses_pinned_models_and_disables_onednn(self):
        with install_fake_paddleocr():
            e = E.PaddleEngine()
        kw = FakePaddle.kwargs
        self.assertIs(kw["enable_mkldnn"], False, "oneDNN must stay off: it breaks inference on paddlepaddle 3.3.1")
        self.assertEqual((kw["text_detection_model_name"], kw["text_recognition_model_name"]), (E.PADDLE_DET_MODEL, E.PADDLE_REC_MODEL))
        self.assertEqual(e.name, "paddleocr")

    def test_inference_parses_text_confidence_and_reading_order(self):
        with install_fake_paddleocr():
            lines, mean, words, low = E.PaddleEngine().read(IMG)
        self.assertEqual(lines, ["Q1. Define watershed", "second"])
        self.assertAlmostEqual(mean, 94.0, places=1)
        self.assertEqual((words, low), (2, 0))

    def test_missing_or_broken_install_is_engine_unavailable(self):
        with mock.patch.dict(sys.modules, {"paddleocr": None}):
            with self.assertRaises(E.EngineUnavailable):
                E.PaddleEngine()

    def test_model_load_failure_is_engine_unavailable(self):
        class Boom:
            def __init__(self, **kw):
                raise RuntimeError("No model hoster is available")

        with install_fake_paddleocr(Boom):
            with self.assertRaisesRegex(E.EngineUnavailable, "could not load its models"):
                E.PaddleEngine()

    def test_runtime_failure_becomes_inference_error_with_the_real_message(self):
        class Fails(FakePaddle):
            def predict(self, arr):
                raise NotImplementedError("(Unimplemented) ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]")

        with install_fake_paddleocr(Fails):
            e = E.PaddleEngine()
            with self.assertRaisesRegex(E.EngineInferenceError, "ConvertPirAttribute2RuntimeAttribute"):
                e.read(IMG)


@unittest.skipUnless(HAS_TESSERACT, "tesseract is not installed")
class TesseractRealInference(unittest.TestCase):
    def test_reads_a_rendered_page(self):
        from worker.smoke import build_scanned_pdf, words_found
        import pypdfium2 as pdfium
        from worker.extract import render_page

        with tempfile.TemporaryDirectory() as d:
            pdf_path = os.path.join(d, "s.pdf")
            build_scanned_pdf(pdf_path)
            pdf = pdfium.PdfDocument(pdf_path)
            try:
                image = render_page(pdf[0], 200)
            finally:
                pdf.close()
        lines, mean, words, low = E.TesseractEngine().read(image)
        self.assertGreaterEqual(len(words_found(lines)), 4, lines)
        self.assertGreater(mean, 50)


class PoolBehaviour(unittest.TestCase):
    def test_auto_uses_paddle_when_healthy_and_creates_it_once(self):
        made = []
        pool = pool_of("auto", counter=made)
        pool.preload()
        for n in range(1, 6):
            r = pool.read(IMG, n)
            self.assertEqual((r.engine, r.fallback_from), ("paddleocr", None))
        self.assertEqual(made, ["paddleocr"], "one engine object for the whole job, not one per page")

    def test_auto_falls_back_for_a_failed_page_and_records_why(self):
        pool = pool_of("auto", paddle=BrokenEngine(fail_pages={2}))
        r1, r2, r3 = pool.read(IMG, 1), pool.read(IMG, 2), pool.read(IMG, 3)
        self.assertEqual([r1.engine, r2.engine, r3.engine], ["paddleocr", "tesseract", "paddleocr"])
        self.assertEqual(r2.fallback_from, "paddleocr")
        self.assertIn("ConvertPirAttribute2RuntimeAttribute", r2.primary_error)
        self.assertEqual(pool.stats.fallback_pages[0][0], 2)
        self.assertIn("fallback used on page(s) 2", pool.summary())

    def test_auto_falls_back_for_every_page_when_paddle_cannot_start(self):
        made = []
        pool = pool_of("auto", paddle=E.EngineUnavailable("PaddleOCR could not load its models"), counter=made)
        pool.preload()
        results = [pool.read(IMG, n) for n in (1, 2, 3)]
        self.assertTrue(all(r.engine == "tesseract" and r.fallback_from == "paddleocr" for r in results))
        self.assertEqual(made.count("paddleocr"), 1, "a failed start is remembered, not retried for each page")

    def test_auto_switches_paddle_off_after_repeated_failures(self):
        broken = BrokenEngine()
        pool = pool_of("auto", paddle=broken)
        for n in range(1, 8):
            self.assertEqual(pool.read(IMG, n).engine, "tesseract")
        self.assertEqual(broken.n, E.PRIMARY_FAILURE_LIMIT, "no more slow failing calls after the limit")
        self.assertIn("switched off", pool.stats.primary_disabled)
        self.assertIn("switched off", pool.summary())

    def test_a_good_page_resets_the_failure_streak(self):
        pool = pool_of("auto", paddle=BrokenEngine(fail_pages={1, 2, 4, 5}))
        engines = [pool.read(IMG, n).engine for n in range(1, 7)]
        self.assertEqual(engines, ["tesseract", "tesseract", "paddleocr", "tesseract", "tesseract", "paddleocr"])
        self.assertIsNone(pool.stats.primary_disabled)

    def test_auto_reports_both_failures_when_the_fallback_fails_too(self):
        pool = pool_of("auto", paddle=BrokenEngine(), tess=E.EngineUnavailable("tesseract is not installed"))
        with self.assertRaises(E.EngineUnavailable) as cm:
            pool.read(IMG, 1) if False else (pool.preload(), pool.read(IMG, 1))
        self.assertIn("tesseract is not installed", str(cm.exception))

    def test_explicit_paddleocr_never_falls_back(self):
        made = []
        pool = pool_of("paddleocr", paddle=BrokenEngine(), counter=made)
        with self.assertRaises(E.EngineInferenceError) as cm:
            pool.read(IMG, 1)
        self.assertIn("ConvertPirAttribute2RuntimeAttribute", str(cm.exception))
        self.assertNotIn("tesseract", made, "Tesseract must not even be created")
        down = pool_of("paddleocr", paddle=E.EngineUnavailable("models missing"))
        with self.assertRaises(E.EngineUnavailable):
            down.preload()

    def test_explicit_tesseract_uses_only_tesseract(self):
        made = []
        pool = pool_of("tesseract", counter=made)
        self.assertEqual(pool.read(IMG, 1).engine, "tesseract")
        self.assertEqual(made, ["tesseract"])

    def test_unknown_engine_name_is_refused(self):
        with self.assertRaises(E.EngineUnavailable):
            E.EnginePool("magic")


class PdfProcessing(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.pdf = os.path.join(self.dir, "p.pdf")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_text_layer_is_used_and_empty_page_is_not(self):
        import pypdfium2 as pdfium

        build_pdf(self.pdf, ["text", "blank"])
        pdf = pdfium.PdfDocument(self.pdf)
        try:
            p1, p2 = pdf[0], pdf[1]
            r1, r2 = read_text_page(p1, 1), read_text_page(p2, 2)
            self.assertEqual((r1.method, r1.engine), ("text", "pdf-text"))
            self.assertIn("watershed", " ".join(r1.lines))
            self.assertIsNone(r1.mean_confidence)
            self.assertTrue(r1.math_hint)
            self.assertIsNone(r2, "a page with no text layer must go to OCR")
        finally:
            pdf.close()

    def test_multipage_order_and_ocr_only_where_needed(self):
        build_pdf(self.pdf, ["text", "scan", "scan", "text", "scan"])
        api, made = FakeApi(), []
        out = process(self.pdf, api, 100, "auto", 100, make_engine=lambda pref: (made.append(pref), pool_of("auto"))[1])
        self.assertEqual(out.total, 5)
        self.assertEqual([(p["page"], p["method"], p["engine"]) for p in api.sent],
                         [(1, "text", "pdf-text"), (2, "ocr", "paddleocr"), (3, "ocr", "paddleocr"), (4, "text", "pdf-text"), (5, "ocr", "paddleocr")])
        self.assertEqual(made, ["auto"], "engine created once, because scans exist")
        self.assertEqual([len(b) for b in api.batches], [5])
        self.assertEqual(api.heartbeats, [5])

    def test_text_only_pdf_never_loads_an_engine(self):
        build_pdf(self.pdf, ["text", "text"])

        def boom(_):
            raise AssertionError("engine must not load for digital pages")

        out = process(self.pdf, FakeApi(), 100, "auto", 72, make_engine=boom)
        self.assertEqual((out.total, out.engine_failed_pages), (2, []))

    def test_page_cap_is_respected(self):
        build_pdf(self.pdf, ["text", "text", "text"])
        api = FakeApi()
        self.assertEqual(process(self.pdf, api, 2, "auto", 72, make_engine=lambda _: None).total, 2)
        self.assertEqual([p["page"] for p in api.sent], [1, 2])

    def test_partial_engine_failure_keeps_other_pages(self):
        build_pdf(self.pdf, ["scan", "scan", "scan", "text"])
        api = FakeApi()
        pool = pool_of("paddleocr", paddle=BrokenEngine(fail_pages={2}))
        out = process(self.pdf, api, 100, "paddleocr", 72, make_engine=lambda _: pool)
        self.assertEqual([p["page"] for p in api.sent], [1, 2, 3, 4], "every page is delivered, in order")
        by = {p["page"]: p for p in api.sent}
        self.assertEqual((by[1]["method"], by[2]["method"], by[3]["method"], by[4]["method"]), ("ocr", "none", "ocr", "text"))
        self.assertEqual([n for n, _ in out.engine_failed_pages], [2])
        self.assertIn("ConvertPirAttribute2RuntimeAttribute", out.engine_failed_pages[0][1])

    def test_auto_fallback_inside_a_job_records_the_engine_per_page(self):
        build_pdf(self.pdf, ["scan", "scan", "scan"])
        api = FakeApi()
        pool = pool_of("auto", paddle=BrokenEngine(fail_pages={2}))
        out = process(self.pdf, api, 100, "auto", 72, make_engine=lambda _: pool)
        self.assertEqual([p["engine"] for p in api.sent], ["paddleocr", "tesseract", "paddleocr"])
        self.assertEqual(out.engine_failed_pages, [])
        self.assertIn("tesseract: 1 page", out.note)
        self.assertIn("fallback used on page(s) 2", out.note)

    def test_unrenderable_page_is_marked_and_the_rest_continue(self):
        build_pdf(self.pdf, ["scan", "scan", "scan"])
        api = FakeApi()
        real = __import__("worker.main", fromlist=["render_page"]).render_page
        calls = {"n": 0}

        def flaky(page, dpi):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RenderError("MemoryError: image too large")
            return real(page, dpi)

        with mock.patch("worker.main.render_page", flaky):
            out = process(self.pdf, api, 100, "auto", 72, make_engine=lambda _: pool_of("auto"))
        self.assertEqual([p["method"] for p in api.sent], ["ocr", "none", "ocr"])
        self.assertEqual([n for n, _ in out.unreadable_pages], [2])
        self.assertEqual(out.engine_failed_pages, [])
        self.assertIn("unreadable page(s) 2", out.note)

    def test_cancel_on_batch_stops_the_job(self):
        build_pdf(self.pdf, ["text", "text"])
        self.assertTrue(process(self.pdf, FakeApi(cancel_on_pages=True), 100, "auto", 72, make_engine=lambda _: None).cancelled)

    def test_cancel_is_noticed_on_a_slow_page_through_the_heartbeat(self):
        build_pdf(self.pdf, ["text"] * 4)

        class CancelOnBeat(FakeApi):
            def heartbeat(self, n):
                super().heartbeat(n)
                return len(self.heartbeats) >= 2

        ticks = iter(range(0, 10_000, 100))  # every page looks like it took 100 s
        api = CancelOnBeat()
        out = process(self.pdf, api, 100, "auto", 72, make_engine=lambda _: None, clock=lambda: next(ticks))
        self.assertTrue(out.cancelled)
        self.assertLess(len(api.sent), 4, "stopped before the last page")

    def test_retry_skips_pages_an_earlier_attempt_stored(self):
        build_pdf(self.pdf, ["scan", "scan", "scan"])
        api = FakeApi()
        seen = []

        class Spy(OkEngine):
            def read(self, image):
                seen.append(1)
                return super().read(image)

        pool = E.EnginePool("auto", factories={"paddleocr": lambda: Spy("paddleocr"), "tesseract": lambda: Spy("tesseract")})
        out = process(self.pdf, api, 100, "auto", 72, make_engine=lambda _: pool, skip_pages=frozenset({1, 2}))
        self.assertEqual([p["page"] for p in api.sent], [3])
        self.assertEqual(len(seen), 1, "only the missing page was read again")
        self.assertEqual(out.total, 3)

    def test_corrupt_pdf_is_reported_not_crashed(self):
        with open(self.pdf, "wb") as f:
            f.write(b"%PDF-1.4\nthis is not a pdf at all")
        with self.assertRaisesRegex(RuntimeError, "PDF cannot be opened"):
            process(self.pdf, FakeApi(), 100, "auto", 72, make_engine=lambda _: None)


class RunFlow(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.pdf = os.path.join(self.dir, "p.pdf")
        build_pdf(self.pdf, ["text", "scan", "scan"])
        self.copy = lambda url, sha, dest: shutil.copy(self.pdf, dest)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def go(self, api, make_engine, env=ENV, fetch=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run(env, api_factory=lambda *_: api, make_engine=make_engine, fetch=fetch or self.copy)
        return code, buf.getvalue()

    def test_success_reports_engines_in_the_note(self):
        api = FakeApi()
        code, _ = self.go(api, lambda _: pool_of("auto"))
        self.assertEqual(code, 0)
        self.assertEqual((api.finished["ok"], api.finished["total"]), (True, 3))
        self.assertIn("paddleocr: 2 pages", api.finished["note"])

    def test_engine_failure_fails_the_job_but_pages_already_sent_stay_sent(self):
        api = FakeApi()
        code, _ = self.go(api, lambda _: pool_of("paddleocr", paddle=BrokenEngine(fail_pages={2})), env={**ENV, "OCR_ENGINE": "paddleocr"})
        self.assertEqual(code, 1)
        self.assertFalse(api.finished["ok"])
        self.assertRegex(api.finished["error"], r"page\(s\) 3: .*ConvertPirAttribute2RuntimeAttribute")  # 2nd OCR read = page 3 (page 1 is text)
        self.assertEqual(len(api.sent), 3, "all three pages were delivered before the job was reported failed")

    def test_engine_unavailable_is_reported(self):
        api = FakeApi()

        def unavailable(_):
            raise E.EngineUnavailable("PaddleOCR is not installed (ImportError)")

        self.assertEqual(self.go(api, unavailable)[0], 1)
        self.assertIn("OCR engine unavailable", api.finished["error"])

    def test_unreadable_page_does_not_fail_the_job(self):
        api = FakeApi()
        real = __import__("worker.main", fromlist=["render_page"]).render_page
        n = {"c": 0}

        def flaky(page, dpi):
            n["c"] += 1
            if n["c"] == 1:
                raise RenderError("broken page")
            return real(page, dpi)

        with mock.patch("worker.main.render_page", flaky):
            code, _ = self.go(api, lambda _: pool_of("auto"))
        self.assertEqual(code, 0)
        self.assertTrue(api.finished["ok"])
        self.assertIn("unreadable page(s) 2", api.finished["note"])

    def test_resume_uses_done_pages_from_the_app(self):
        api = FakeApi(done_pages=[2, 3])
        self.assertEqual(self.go(api, lambda _: None)[0], 0)
        self.assertEqual([p["page"] for p in api.sent], [1])

    def test_cancel_is_reported_as_cancelled(self):
        api = FakeApi(cancel_on_pages=True)
        code, _ = self.go(api, lambda _: pool_of("auto"))
        self.assertEqual(code, 0)
        self.assertTrue(api.finished["cancelled"])

    def test_corrupt_download_fails_with_a_clear_message(self):
        api = FakeApi()

        def bad(url, sha, dest):
            with open(dest, "wb") as f:
                f.write(b"not a pdf")

        self.assertEqual(self.go(api, lambda _: pool_of("auto"), fetch=bad)[0], 1)
        self.assertIn("PDF cannot be opened", api.finished["error"])

    def test_temp_directory_is_removed_after_success_and_after_failure(self):
        seen = []

        def spy(url, sha, dest):
            seen.append(os.path.dirname(dest))
            shutil.copy(self.pdf, dest)

        self.go(FakeApi(), lambda _: pool_of("auto"), fetch=spy)
        self.go(FakeApi(), lambda _: (_ for _ in ()).throw(E.EngineUnavailable("x")), fetch=spy)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(not os.path.exists(d) for d in seen))

    def test_logs_never_contain_the_signed_url_or_the_secret(self):
        api = FakeApi()
        _, out = self.go(api, lambda _: pool_of("auto"))
        self.assertNotIn("SECRETSIG", out)
        self.assertNotIn("example.invalid", out)
        self.assertNotIn(ENV["OCR_WORKER_SECRET"], out)
        self.assertIn('"event":"job_done"', out)

    def test_config_problems_exit_2(self):
        self.assertEqual(run({"JOB_ID": "../etc", "APP_URL": "x", "OCR_WORKER_SECRET": "s" * 30}), 2)


class LoggingAndRendering(unittest.TestCase):
    def test_redact_removes_urls_and_secrets(self):
        logmod.register_secret("topsecretvalue123")
        text = logmod.redact("GET https://b2.example/file?X-Amz-Signature=abc failed, key topsecretvalue123")
        self.assertNotIn("abc", text)
        self.assertNotIn("topsecretvalue123", text)
        self.assertIn("<url>", text)

    def test_brief_error_is_one_line_and_clean(self):
        e = RuntimeError("first line https://x.example/a?sig=1\nsecond line")
        self.assertEqual(logmod.brief_error(e), "RuntimeError: first line <url>")

    def test_oversized_pages_are_scaled_down(self):
        self.assertAlmostEqual(render_scale(612, 792, 200), 200 / 72)
        big = render_scale(5000, 7000, 200)
        self.assertLessEqual(5000 * 7000 * big * big, MAX_RENDER_PIXELS * 1.001)
        with self.assertRaises(RenderError):
            render_scale(0, 100, 200)

    def test_helpers(self):
        self.assertEqual(clean_lines("a  b\r\n\n c "), ["a b", "c"])
        self.assertFalse(has_text_layer(["12 ..", "--"]))
        self.assertFalse(math_hint(["Define watershed and describe it."]))
        self.assertTrue(math_hint(["plain words only"], mean_confidence=60))
        lines = group_boxes([(100, 50, 140, 70, "world", 90), (10, 52, 60, 72, "hello", 80), (10, 120, 50, 140, "next", 99)])
        self.assertEqual([t for t, _ in lines], ["hello world", "next"])


@unittest.skipUnless(HAS_TESSERACT, "tesseract is not installed")
class SmokeModule(unittest.TestCase):
    def test_tesseract_smoke_passes_on_a_real_scanned_pdf(self):
        from worker.smoke import check_engine

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = check_engine("tesseract")
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["pageMethod"], r["pageEngine"]), ("ocr", "tesseract"))

    def test_smoke_fails_loudly_when_the_engine_cannot_start(self):
        from worker import smoke

        with mock.patch.dict(sys.modules, {"paddleocr": None}), contextlib.redirect_stdout(io.StringIO()):
            r = smoke.check_engine("paddleocr")
            code = smoke.main(["--engine", "paddleocr"])
        self.assertFalse(r["ok"])
        self.assertIn("PaddleOCR", r["detail"])
        self.assertEqual(code, 1)


class ApiClient(unittest.TestCase):
    class Resp:
        def __init__(self, status, data):
            self.status_code, self._d = status, data

        def json(self):
            if self._d is None:
                raise ValueError("no json")
            return self._d

    class Session:
        def __init__(self, answers):
            self.answers, self.calls = list(answers), []

        def post(self, url, json=None, headers=None, timeout=None):
            self.calls.append((url, json, headers))
            a = self.answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a

    def test_retries_server_errors_but_not_client_errors(self):
        R, S = self.Resp, self.Session
        s = S([R(503, {}), R(200, {"ok": True, "lockToken": "T"})])
        api = Api("https://app.example/", "x" * 30, session=s, sleep=lambda _: None)
        self.assertEqual(api.claim("ocr_1")["lockToken"], "T")
        self.assertEqual(len(s.calls), 2)
        self.assertEqual(s.calls[0][0], "https://app.example/api/ocr/worker")
        self.assertEqual(s.calls[0][2]["Authorization"], "Bearer " + "x" * 30)
        s2 = S([R(409, {"ok": False, "error": "locked"})])
        with self.assertRaises(ApiError) as cm:
            Api("https://app.example", "x" * 30, session=s2, sleep=lambda _: None).claim("ocr_1")
        self.assertEqual((cm.exception.status, len(s2.calls)), (409, 1))

    def test_token_is_sent_after_claim_and_https_is_required(self):
        R, S = self.Resp, self.Session
        s = S([R(200, {"ok": True, "lockToken": "T"}), R(200, {"ok": True, "cancel": True})])
        api = Api("https://a.example", "x" * 30, session=s, sleep=lambda _: None)
        api.claim("ocr_1")
        self.assertTrue(api.heartbeat(3))
        self.assertEqual(s.calls[1][1]["lockToken"], "T")
        with self.assertRaises(ValueError):
            Api("http://a.example", "x" * 30)

    def test_finish_sends_the_engine_note(self):
        R, S = self.Resp, self.Session
        s = S([R(200, {"ok": True, "lockToken": "T"}), R(200, {"ok": True})])
        api = Api("https://a.example", "x" * 30, session=s, sleep=lambda _: None)
        api.claim("ocr_1")
        api.finish(True, 3, note="paddleocr: 2 pages")
        self.assertEqual(s.calls[1][1]["note"], "paddleocr: 2 pages")

    def test_gives_up_after_retries(self):
        R, S = self.Resp, self.Session
        s = S([R(502, {})] * 4)
        with self.assertRaises(ApiError):
            Api("https://a.example", "x" * 30, session=s, sleep=lambda _: None).call("heartbeat")


if __name__ == "__main__":
    unittest.main()
