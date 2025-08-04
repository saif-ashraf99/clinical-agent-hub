"""Orchestrator micro‑service.

The orchestrator coordinates calls between the retrieval, vision, LLM and
redaction services to produce a context‑aware, uncertainty‑aware response to
clinical questions.  It enforces harm reduction strategies by asking
clarifying questions or escalating to human clinicians when confidence is
low, and it logs all interactions for auditability.  Clinician feedback can
also be recorded through a dedicated endpoint to enable continual improvement.
"""

import json
import logging
import os
from datetime import datetime
from typing import List, Dict, Any

import aiofiles
import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from clinical_ai.common.models import (
    OrchestratorRequest,
    OrchestratorResponse,
    Document,
    LLMRequest,
    LLMResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from clinical_ai.common.utils import compute_uncertainty, load_prompt_template


REQUEST_COUNT = Counter(
    "orchestrator_requests_total",
    "Total number of requests to the orchestrator",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "orchestrator_request_latency_seconds",
    "Request latency for the orchestrator",
    ["endpoint"],
)


app = FastAPI(title="Orchestrator Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration: endpoints of internal services (overridable via environment)
RETRIEVAL_URL = os.environ.get("RETRIEVAL_URL", "http://localhost:8001")
LLM_URL = os.environ.get("LLM_URL", "http://localhost:8002")
VISION_URL = os.environ.get("VISION_URL", "http://localhost:8003")
REDACTION_URL = os.environ.get("REDACTION_URL", "http://localhost:8004")

# Load sample patient info at startup
PATIENTS: Dict[str, Dict[str, Any]] = {}

# Logging setup
log_dir = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
os.makedirs(log_dir, exist_ok=True)
audit_log_path = os.path.join(log_dir, "audit.log")
logging.basicConfig(
    filename=audit_log_path,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

prompt_template = {}


@app.on_event("startup")
async def startup_event() -> None:
    """Load sample patient data and prompt template."""
    global PATIENTS, prompt_template
    data_path = os.environ.get(
        "SAMPLE_DATA_PATH",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_patients.json")),
    )
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            patients = json.load(f)
        PATIENTS = {p["patient_id"]: p for p in patients}
    except Exception as exc:
        print(f"Failed to load patient data: {exc}")
        PATIENTS = {}
    # Load prompt for clarifying question
    prompt_template = load_prompt_template("example_prompts")


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


async def call_retrieval(question: str, k: int = 5) -> List[Document]:
    """Call the retrieval service to get relevant documents."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        payload = {"query": question, "k": k}
        r = await client.post(f"{RETRIEVAL_URL}/search", json=payload)
        r.raise_for_status()
        data = r.json()
        docs = []
        for item in data.get("results", []):
            docs.append(Document(**item))
        return docs


async def call_vision(file_path: str) -> List[float]:
    """Call the vision service to extract image features from a local file."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, "application/octet-stream")}
            r = await client.post(f"{VISION_URL}/extract_features", files=files)
            r.raise_for_status()
            data = r.json()
            return data.get("features", [])


async def call_llm(question: str, context: List[str], doc_ids: List[int], patient_info: Dict[str, Any], image_features: List[float]) -> LLMResponse:
    """Call the LLM service to generate an answer."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        payload = {
            "question": question,
            "context": context,
            "doc_ids": doc_ids,
            "patient_info": patient_info,
            "image_features": image_features or None,
        }
        r = await client.post(f"{LLM_URL}/generate", json=payload)
        r.raise_for_status()
        data = r.json()
        return LLMResponse(**data)


@app.post("/chat", response_model=OrchestratorResponse)
async def chat(req: OrchestratorRequest) -> OrchestratorResponse:
    """Handle a user question by orchestrating retrieval, vision and generation."""
    with REQUEST_LATENCY.labels(endpoint="chat").time():
        try:
            # Retrieve context documents
            retrieved_docs = await call_retrieval(req.question, k=5)
            # Filter docs by patient_id if available in metadata
            filtered_docs = [d for d in retrieved_docs if d.metadata.get("patient_id") == req.patient_id]
            # If no docs found, attempt retrieving by patient_id only
            if not filtered_docs:
                alt_docs = await call_retrieval(req.patient_id, k=1)
                filtered_docs = alt_docs
            context_texts = [doc.text for doc in filtered_docs]
            doc_ids = [doc.id for doc in filtered_docs]
            # Image features
            image_features: List[float] = []
            if req.images:
                for fname in req.images:
                    # Determine absolute path relative to data/sample_images
                    img_path = fname
                    if not os.path.isabs(img_path):
                        img_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_images", fname)
                    try:
                        feats = await call_vision(img_path)
                        image_features.extend(feats)
                    except Exception as exc:
                        # Log but continue
                        logging.warning(f"Vision service call failed for {fname}: {exc}")
            # Patient info
            patient_info = PATIENTS.get(req.patient_id, {})
            # Call LLM
            llm_resp = await call_llm(req.question, context_texts, doc_ids, patient_info, image_features)
            # Determine action based on confidence
            conf = llm_resp.confidence
            if conf < 0.3:
                action = "escalate"
                clarifying_question = None
            elif conf < 0.6:
                action = "clarify"
                clarifying_question = prompt_template.get("clarifying_question", "Could you please provide more details?")
            else:
                action = "answer"
                clarifying_question = None
            # Build response
            response = OrchestratorResponse(
                answer=llm_resp.answer,
                confidence=conf,
                action=action,
                evidence=filtered_docs,
                clarifying_question=clarifying_question,
            )
            # Log audit information
            try:
                logging.info(
                    json.dumps(
                        {
                            "timestamp": datetime.utcnow().isoformat(),
                            "patient_id": req.patient_id,
                            "question": req.question,
                            "doc_ids": doc_ids,
                            "answer": llm_resp.answer,
                            "confidence": conf,
                            "action": action,
                        }
                    )
                )
            except Exception:
                pass
            REQUEST_COUNT.labels(endpoint="chat", method="POST", status="success").inc()
            return response
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="chat", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(req: FeedbackRequest) -> FeedbackResponse:
    """Accept clinician feedback for a model response."""
    try:
        feedback_path = os.path.join(log_dir, "feedback.json")
        # Append feedback as a new line JSON record
        async with aiofiles.open(feedback_path, "a", encoding="utf-8") as f:
            await f.write(json.dumps(req.dict()) + "\n")
        return FeedbackResponse(message="Thank you for your feedback.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))