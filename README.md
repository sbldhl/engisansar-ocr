# EngiSansar OCR worker

Reads scanned past-question PDFs for EngiSansar. Runs on GitHub Actions. Public repo, no data inside.

## What it does
- Gets one job id from the app (workflow_dispatch).
- Asks the app for a short private download link for that one PDF, checks the SHA-256.
- Reads each page: PDF text layer first, OCR only for pages with no text.
- Sends raw page lines, confidence and engine name back in batches of 5.
- Stops if the admin cancels. Reports any failure so the app can retry.

## What it never holds
- No database URL, no storage keys, no AI keys. One secret only: `OCR_WORKER_SECRET`.
- Never commit PDFs or `.env` files (see `.gitignore`).

## Setup
See `docs/OCR_AND_QUESTION_INTELLIGENCE.md` in the EngiSansar project. In short:
1. Secret `OCR_WORKER_SECRET`, variable `APP_URL`, optional variable `OCR_ENGINE`.
2. Optional `tick.yml` needs secret `CRON_SECRET`.
3. The app needs `GITHUB_OCR_REPO` and `GITHUB_DISPATCH_TOKEN`.

## Security notes
- Triggers: `workflow_dispatch` and `schedule` only. No pull request trigger, so forks cannot read secrets.
- Inputs are checked and passed through environment variables, never pasted into shell code.
- The app URL comes from the repository variable `APP_URL`; a different input is refused. This stops a stolen dispatch token from sending the worker secret to another site.
- Pin the actions to commit SHAs in your own copy if you want stronger supply-chain protection.

## Local test
```
pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
```
The tests build a small PDF and use fake engines and a fake API. They do not run PaddleOCR.

## Licences
- pypdfium2: BSD-3 or Apache-2.0. requests: Apache-2.0. Pillow: HPND. PaddleOCR: Apache-2.0. Tesseract: Apache-2.0.
- Check the licence of every OCR model that PaddleOCR downloads before commercial use.
- PyMuPDF is not used because it is AGPL-3.0.
