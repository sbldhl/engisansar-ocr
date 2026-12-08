"""Tests against the REAL installed PaddlePaddle / PaddleOCR (skipped when they are not installed).
They need no model download, so they run anywhere the packages install.

What they prove:
- The pinned paddlepaddle can run a PIR model on CPU with oneDNN off (the setting the worker uses).
- The arguments the worker passes to PaddleOCR are accepted by the installed PaddleOCR version.
What they do NOT prove: that the PP-OCR models read text. Only `python -m worker.smoke` does that (it downloads the models).
"""
import inspect
import os
import tempfile
import unittest

try:
    import numpy as np
    import paddle
    import paddle.nn as nn
    import paddle.nn.functional as F
    from paddle import inference
    from paddle.static import InputSpec

    HAVE_PADDLE = True
except Exception:  # noqa: BLE001
    HAVE_PADDLE = False

try:
    import paddleocr
    from paddleocr import PaddleOCR
    from paddleocr._common_args import parse_common_args

    HAVE_PADDLEOCR = True
except Exception:  # noqa: BLE001
    HAVE_PADDLEOCR = False


def _save_interpolate_model(folder: str) -> str:
    """conv -> interpolate with a float scale list, the op family PP-OCR detection (FPN / DB head) uses."""

    class Net(nn.Layer):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = nn.Conv2D(3, 8, 3, padding=1), nn.Conv2D(8, 1, 3, padding=1)

        def forward(self, x):
            y = F.interpolate(F.relu(self.c1(x)), scale_factor=[2.0, 2.0], mode="nearest")
            y = F.interpolate(y, scale_factor=[0.5, 0.5], mode="bilinear")
            return F.sigmoid(self.c2(y))

    net = Net()
    net.eval()
    paddle.jit.save(net, os.path.join(folder, "m"), input_spec=[InputSpec([None, 3, None, None], "float32")])
    return folder


def _run(folder: str, mkldnn: bool):
    model = [f for f in os.listdir(folder) if f.endswith((".json", ".pdmodel"))][0]
    cfg = inference.Config(os.path.join(folder, model), os.path.join(folder, "m.pdiparams"))
    cfg.disable_gpu()
    cfg.enable_mkldnn() if mkldnn else cfg.disable_mkldnn()
    cfg.disable_glog_info()
    pred = inference.create_predictor(cfg)
    h = pred.get_input_handle(pred.get_input_names()[0])
    h.reshape([1, 3, 64, 64])
    h.copy_from_cpu(np.random.rand(1, 3, 64, 64).astype("float32"))
    pred.run()
    return pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu().shape


@unittest.skipUnless(HAVE_PADDLE, "paddlepaddle is not installed")
class PaddleRuntime(unittest.TestCase):
    def test_pinned_paddle_is_the_tested_version(self):
        self.assertEqual(paddle.__version__, "3.3.1", "requirements-ocr.txt and the tested runtime must agree")

    def test_cpu_inference_works_with_onednn_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            _save_interpolate_model(d)
            self.assertEqual(_run(d, mkldnn=False), (1, 1, 64, 64))

    def test_onednn_status_is_reported_for_the_record(self):
        """Not an assertion about a bug: it tells a maintainer whether a newer Paddle fixed oneDNN, so the workaround can be revisited."""
        with tempfile.TemporaryDirectory() as d:
            _save_interpolate_model(d)
            try:
                _run(d, mkldnn=True)
                print("\n[info] oneDNN inference works on this paddle build; the enable_mkldnn=False workaround may no longer be needed")
            except Exception as e:  # noqa: BLE001
                self.assertIn("ConvertPirAttribute2RuntimeAttribute", str(e), "oneDNN failed for a reason other than the known one")
                print("\n[info] oneDNN still fails with the known PIR attribute error; keep enable_mkldnn=False")


@unittest.skipUnless(HAVE_PADDLEOCR, "paddleocr is not installed")
class PaddleOcrArguments(unittest.TestCase):
    def test_installed_paddleocr_accepts_the_arguments_the_worker_passes(self):
        from worker.engines import PADDLE_DET_MODEL, PADDLE_REC_MODEL  # noqa: F401

        common = parse_common_args({"enable_mkldnn": False, "cpu_threads": 2}, default_enable_hpi=False)
        self.assertIs(common["enable_mkldnn"], False)
        params = inspect.signature(PaddleOCR.__init__).parameters
        for name in ("text_detection_model_name", "text_recognition_model_name", "use_doc_orientation_classify", "use_doc_unwarping", "use_textline_orientation"):
            self.assertIn(name, params)
        with self.assertRaises(ValueError):
            parse_common_args({"definitely_not_an_option": 1}, default_enable_hpi=False)

    def test_pinned_paddleocr_version(self):
        from importlib.metadata import version

        self.assertEqual(version("paddleocr"), "3.8.0")


if __name__ == "__main__":
    unittest.main()
