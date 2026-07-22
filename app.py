"""
Multimodal QA API
=================
POST /answer-image
    Request : {"image_base64": "<base64 PNG/JPEG>", "question": "<question>"}
    Response: {"answer": "<string>"}

Uses Google Gemini as the multimodal model. CORS is fully enabled so the
grader (a Cloudflare Worker) can call the endpoint from any origin.
"""

import base64
import binascii
import os
import re

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
# Primary provider: AI Pipe (IITM course proxy, OpenAI-compatible).
#   Get the token from https://aipipe.org/login
AIPIPE_TOKEN = os.environ.get("AIPIPE_TOKEN", "")
AIPIPE_BASE_URL = os.environ.get(
    "AIPIPE_BASE_URL", "https://aipipe.org/openrouter/v1"
)
# Vision-capable model routed via OpenRouter through AI Pipe.
AIPIPE_MODEL = os.environ.get("AIPIPE_MODEL", "openai/gpt-4o-mini")

# Optional fallback provider: Google Gemini direct.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

SYSTEM_PROMPT = (
    "You are a precise data-extraction assistant for scanned academic and "
    "administrative documents (sales charts, receipts, invoices, tables, pie "
    "charts and bar charts).\n"
    "Answer the user's question using ONLY the information visible in the "
    "image.\n"
    "Rules for your reply:\n"
    "- Reply with the answer value ONLY. No explanation, no sentence, no "
    "label, no units, no currency symbols.\n"
    "- If the answer is a number, output just the number (e.g. 4089.35). Do "
    "not add thousands separators, currency symbols, or units.\n"
    "- If the question asks for a total/sum/average, compute it from the "
    "values in the image and output only the resulting number.\n"
    "- If the answer is a category or text label, output just that label.\n"
    "- Do not wrap the answer in quotes."
)

app = FastAPI(title="Multimodal QA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnswerRequest(BaseModel):
    image_base64: str
    question: str


def _clean_base64(data: str) -> str:
    """Strip data-URI prefix and whitespace from a base64 string."""
    data = data.strip()
    if data.startswith("data:"):
        # e.g. data:image/png;base64,XXXX
        data = data.split(",", 1)[-1]
    # Remove any stray whitespace/newlines inside the payload.
    return re.sub(r"\s+", "", data)


def _detect_mime(raw: bytes) -> str:
    """Best-effort image mime-type detection from magic bytes."""
    if raw.startswith(b"\x89PNG"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"GIF8"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _postprocess(answer: str) -> str:
    """Tidy the model output so numeric answers are bare numbers.

    Conservative: only normalises answers that are *essentially* numeric
    (a number optionally wrapped in currency symbols / units / commas / %).
    Text/label answers are returned unchanged so we never turn a label like
    "Q3" into "3".
    """
    answer = answer.strip().strip('"').strip("'").strip()

    # Strip a leading label such as "Answer:", "The total is", etc.
    answer = re.sub(
        r"^(the\s+)?(answer|total|sum|value|result|maximum|minimum)\s*(is|:)\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Drop a single trailing sentence period.
    candidate = answer[:-1].strip() if answer.endswith(".") else answer

    # Try to reduce to a bare number by removing currency/unit/percent noise.
    tmp = re.sub(r"[₹$£€]", "", candidate)
    tmp = re.sub(r"\b(rs|inr|usd|eur|gbp)\b\.?", "", tmp, flags=re.IGNORECASE)
    tmp = tmp.replace("%", "").replace(",", "").strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", tmp):
        return tmp

    return candidate


async def _ask_aipipe(image_b64: str, mime: str, question: str) -> str:
    """Query an OpenAI-compatible vision model via the AI Pipe proxy."""
    payload = {
        "model": AIPIPE_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Question: {question}"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{image_b64}"
                        },
                    },
                ],
            },
        ],
    }
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            f"{AIPIPE_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {AIPIPE_TOKEN}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError):
        return ""


async def _ask_gemini(image_b64: str, mime: str, question: str) -> str:
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": f"Question: {question}"},
                    {"inline_data": {"mime_type": mime, "data": image_b64}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 256},
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            GEMINI_URL,
            params={"key": GEMINI_API_KEY},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError):
        return ""


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "Multimodal QA API",
        "endpoint": "POST /answer-image",
    }


def _active_provider() -> str:
    if AIPIPE_TOKEN:
        return "aipipe"
    if GEMINI_API_KEY:
        return "gemini"
    return ""


@app.get("/health")
async def health():
    provider = _active_provider()
    return {
        "status": "ok",
        "model_configured": bool(provider),
        "provider": provider or None,
        "model": AIPIPE_MODEL if provider == "aipipe" else (
            GEMINI_MODEL if provider == "gemini" else None
        ),
    }


@app.post("/answer-image")
async def answer_image(req: AnswerRequest):
    provider = _active_provider()
    if not provider:
        return {"answer": "", "error": "no model configured (set AIPIPE_TOKEN or GEMINI_API_KEY)"}

    cleaned = _clean_base64(req.image_base64)
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except (binascii.Error, ValueError):
        return {"answer": "", "error": "invalid base64 image"}

    mime = _detect_mime(raw)
    # Re-encode to guarantee clean base64 for the model.
    clean_b64 = base64.b64encode(raw).decode("ascii")

    try:
        if provider == "aipipe":
            raw_answer = await _ask_aipipe(clean_b64, mime, req.question)
        else:
            raw_answer = await _ask_gemini(clean_b64, mime, req.question)
    except httpx.HTTPStatusError as exc:
        return {"answer": "", "error": f"model error: {exc.response.text}"}
    except Exception as exc:  # noqa: BLE001
        return {"answer": "", "error": f"model error: {exc}"}

    return {"answer": _postprocess(raw_answer)}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
