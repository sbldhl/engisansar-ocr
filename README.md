# EngiSansar OCR worker

Reads scanned past-question PDFs for EngiSansar. Runs on GitHub Actions. Public repo, no data inside.

## What it does
- Gets one job id from the app (workflow_dispatch).
- Asks the app for a short private download link for that one PDF, checks the SHA-256.
- Reads each page: PDF text layer first, OCR only for pages with no text.
- Sends raw page lines, confidence and the engine that really read each page, in batches of 5.
- Stops if the admin cancels. Reports any failure so the app can retry. A retry skips pages already stored.

## What it never holds
- No database URL, no storage keys, no AI keys. One secret only: `OCR_WORKER_SECRET`.
- Never commit PDFs or `.env` files (see `.gitignore`).

## OCR engines (`OCR_ENGINE`)
| Value | What happens |
|---|---|
| `auto` (default) | PaddleOCR first. If it cannot start, or fails on a page, Tesseract reads that page. The page records `tesseract` as its engine, and the job note says why. After 3 PaddleOCR failures in a row it is switched off for the rest of the job. |
| `paddleocr` | PaddleOCR only. A failure is reported. The job is marked failed so you see it. Tesseract is never used. Pages that worked are kept. |
| `tesseract` | Tesseract only. |

- Each engine starts once per job, not once per page.
- A page whose image cannot be made (broken page) is stored as unreadable and the job still completes.
- Every GitHub run first runs `python -m worker.smoke`, which reads a real image-only PDF. If that fails, the run fails before it touches any paper.

## Why the old setup failed, and the fix
- Error: `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]` (oneDNN executor).
- Cause: PaddleOCR 3.x turns oneDNN (MKLDNN) on by default for CPU. On paddlepaddle 3.3.1 the oneDNN executor cannot convert a float-list attribute (the `scale` of an interpolate op, which PP-OCR detection models use). The old requirement `paddlepaddle>=3.0,<4` let pip install that build.
- Reproduced here with a small model (conv + interpolate), no PP-OCR download needed: oneDNN on = same error. oneDNN off = works. Same model passed with oneDNN on paddlepaddle 3.0.0, 3.1.1 and 3.2.2, so this is a 3.3.1 problem. See `tests/test_paddle_runtime.py`.
- Fix: exact pins (`requirements-ocr.txt` + `constraints-ocr.txt`) and `enable_mkldnn=False` in `worker/engines.py`. No extra environment variable is needed.
- Still to confirm on a real run: that the PP-OCRv6 models read text on the GitHub runner. Only the smoke test can show that.

## Setup
See `docs/OCR_AND_QUESTION_INTELLIGENCE.md` in the EngiSansar project. In short:
1. Secret `OCR_WORKER_SECRET`, variable `APP_URL`, optional variable `OCR_ENGINE`.
2. Optional `tick.yml` needs secret `CRON_SECRET`.
3. The app needs `GITHUB_OCR_REPO` and `GITHUB_DISPATCH_TOKEN`.

## Security notes
- `ocr.yml` and `tick.yml` use `workflow_dispatch` and `schedule` only, so forks cannot read secrets. `ci.yml` also runs on push and pull requests, and uses no secrets at all.
- Inputs are checked and passed through environment variables, never pasted into shell code.
- The app URL comes from the repository variable `APP_URL`; a different input is refused. This stops a stolen dispatch token from sending the worker secret to another site.
- Pin the actions to commit SHAs in your own copy if you want stronger supply-chain protection.

## Local test
```
pip install -r requirements.txt -r requirements-ocr.txt -c constraints-ocr.txt
sudo apt-get install tesseract-ocr          # for the Tesseract tests
python -m unittest discover -s tests -t . -v
python -m worker.smoke --engine auto        # real OCR; downloads the PaddleOCR models on first run
```
- Python 3.12 is the tested version.
- Unit tests use hand-built PDFs, a fake app API, real Tesseract, and the real PaddlePaddle runtime. They skip parts whose package is missing.
- The smoke test is the only step that proves PaddleOCR reads text. It needs internet access for the model download.

## Licences
- pypdfium2: BSD-3 or Apache-2.0. requests: Apache-2.0. Pillow: HPND. PaddleOCR: Apache-2.0. Tesseract: Apache-2.0.
- Check the licence of every OCR model that PaddleOCR downloads before commercial use.
- PyMuPDF is not used because it is AGPL-3.0.
