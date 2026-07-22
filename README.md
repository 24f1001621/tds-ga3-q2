# Multimodal QA API

A small FastAPI service that answers natural-language questions about scanned
documents (tables, receipts, invoices, pie/bar charts) using **Google Gemini**.

## API

`POST /answer-image`

```json
// request
{ "image_base64": "<base64 PNG/JPEG>", "question": "..." }
// response
{ "answer": "..." }
```

- `answer` is always a **string**. Numeric answers are returned as bare numbers
  (e.g. `"4089.35"`) with no currency symbols or units.
- **CORS** is enabled for all origins, so a Cloudflare Worker grader can call it.
- Extra helper routes: `GET /` and `GET /health`.

## Local run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here      # from https://aistudio.google.com/apikey
uvicorn app:app --reload --port 8000
```

Smoke test (also needs `pip install matplotlib`):

```bash
python test_local.py http://localhost:8000
```

## Deploy to Render

1. Push this folder to a GitHub repo.
2. On <https://dashboard.render.com> → **New → Web Service** → connect the repo.
   Render auto-detects `render.yaml`. (Or set manually:)
   - **Runtime:** Python
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
3. Under **Environment**, add a secret:
   - `GEMINI_API_KEY = <your key>`
   - (optional) `GEMINI_MODEL = gemini-2.0-flash`
4. Deploy. Your base URL will look like `https://<name>.onrender.com`.

## Verify the live deployment

```bash
curl -s https://<name>.onrender.com/health

curl -s -X POST https://<name>.onrender.com/answer-image \
  -H 'Content-Type: application/json' \
  -d '{"image_base64":"<base64>","question":"What is the total?"}'
```

## Submit

Submit the base URL, e.g. `https://<name>.onrender.com`
(the grader appends `/answer-image`).

> Note: Render free instances sleep after inactivity; the first request can take
> ~30–60s to wake. Hit `/health` once before grading to warm it up.
