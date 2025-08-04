"""Redaction micro‑service.

This service performs OCR and PII detection on input text or images.  It
implements a hybrid rule‑based approach to identify common types of personally
identifiable information such as names, emails, phone numbers and dates.  The
service returns a redacted version of the input along with a list of all
detected PII items.  Although the implementation here is simple, it can be
extended to use transformer‑based NER models or LLMs for more robust
deidentification.  

Note: For OCR functionality the `pytesseract` library requires that the
Tesseract binary is installed in the runtime environment.  In Docker
deployments ensure that the appropriate system package is available.
"""

import io
import re
from typing import List, Dict

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from PIL import Image

try:
    import pytesseract
except ImportError:
    pytesseract = None  # type: ignore


REQUEST_COUNT = Counter(
    "redaction_requests_total",
    "Total number of requests to the redaction service",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "redaction_request_latency_seconds",
    "Request latency for the redaction service",
    ["endpoint"],
)

app = FastAPI(title="Redaction Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RedactTextRequest(BaseModel):
    text: str


class RedactTextResponse(BaseModel):
    redacted_text: str
    pii: List[str]


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


def detect_pii(text: str) -> List[str]:
    """Detect simple PII patterns in the given text."""
    patterns = [
        # Emails
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        # Phone numbers (simple heuristic)
        r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,}\d{2,4}\b",
        # Dates (dd/mm/yyyy or mm/dd/yyyy)
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        # Social security number (US style)
        r"\b\d{3}-\d{2}-\d{4}\b",
    ]
    # Names: look for two capitalised words (very naive)
    name_pattern = r"\b[A-Z][a-z]+\s[A-Z][a-z]+\b"
    patterns.append(name_pattern)
    found: List[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, text):
            found.append(match)
    return found


def redact_text(text: str) -> RedactTextResponse:
    """Redact PII from the input text using simple heuristics."""
    pii_items = detect_pii(text)
    redacted = text
    for item in pii_items:
        # Escape regex special chars in item before replacement
        escaped = re.escape(item)
        redacted = re.sub(escaped, "[REDACTED]", redacted)
    return RedactTextResponse(redacted_text=redacted, pii=pii_items)


@app.post("/redact_text", response_model=RedactTextResponse)
async def redact_text_endpoint(req: RedactTextRequest) -> RedactTextResponse:
    """Redact PII from raw text."""
    with REQUEST_LATENCY.labels(endpoint="redact_text").time():
        try:
            resp = redact_text(req.text)
            REQUEST_COUNT.labels(endpoint="redact_text", method="POST", status="success").inc()
            return resp
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="redact_text", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))


class RedactImageResponse(BaseModel):
    redacted_text: str
    pii: List[str]


@app.post("/redact_image", response_model=RedactImageResponse)
async def redact_image(file: UploadFile = File(...)) -> RedactImageResponse:
    """Perform OCR on an uploaded image and redact any PII detected in the text."""
    with REQUEST_LATENCY.labels(endpoint="redact_image").time():
        if pytesseract is None:
            raise HTTPException(status_code=500, detail="pytesseract not installed")
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            text = pytesseract.image_to_string(image)
            resp = redact_text(text)
            REQUEST_COUNT.labels(endpoint="redact_image", method="POST", status="success").inc()
            return RedactImageResponse(redacted_text=resp.redacted_text, pii=resp.pii)
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="redact_image", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))