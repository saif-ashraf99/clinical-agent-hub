"""LLM micro‑service.

This service hosts a small generative language model (Flan‑T5) and exposes an
API to generate answers given a question and contextual documents.  It
computes a simple confidence score based on embedding similarity between the
generated answer and the provided context.  The model can optionally be
fine‑tuned via LoRA; see the PEFT library for details.
"""

import os
import json
from typing import List, Dict, Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from clinical_ai.common.models import LLMRequest, LLMResponse
from clinical_ai.common.utils import (
    load_prompt_template,
    embed_texts,
    embed_text,
    cosine_similarity,
)

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

try:
    from peft import PeftModel, PeftConfig
except Exception:
    PeftModel = None  # type: ignore
    PeftConfig = None  # type: ignore


REQUEST_COUNT = Counter(
    "llm_requests_total",
    "Total number of requests to the LLM service",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "llm_request_latency_seconds",
    "Request latency for the LLM service",
    ["endpoint"],
)

app = FastAPI(title="LLM Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
tokenizer = None
model = None
prompt_template: Dict[str, Any] = {}


def load_model() -> None:
    """Load the base model and optionally a PEFT model."""
    global tokenizer, model
    if tokenizer is not None and model is not None:
        return
    model_name = os.environ.get("LLM_MODEL_NAME", "google/flan-t5-small")
    # Load base model and tokenizer
    tokenizer_local = AutoTokenizer.from_pretrained(model_name)
    model_local = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    # If a LoRA/PEFT model is provided, load it
    peft_path = os.environ.get("PEFT_MODEL_PATH")
    if peft_path and PeftModel is not None:
        if os.path.exists(peft_path):
            config = PeftConfig.from_pretrained(peft_path)
            model_local = PeftModel.from_pretrained(model_local, peft_path)
        else:
            raise RuntimeError(f"PEFT model path {peft_path} does not exist")
    tokenizer = tokenizer_local
    model = model_local
    model.eval()


@app.on_event("startup")
async def startup_event() -> None:
    """Load the model and the default prompt template on startup."""
    load_model()
    # load default prompt template
    global prompt_template
    prompt_template = load_prompt_template("example_prompts")


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


def build_prompt(request: LLMRequest) -> str:
    """Construct the input prompt from template and request fields."""
    # Combine context into a numbered list for citations
    context_segments: List[str] = []
    for i, doc in enumerate(request.context):
        context_segments.append(f"[{i+1}] {doc}")
    context_text = "\n".join(context_segments)
    patient_info = request.patient_info or {}
    # Fill template
    template = prompt_template.get("template", "")
    prompt = template.replace("{{patient_info}}", json.dumps(patient_info, ensure_ascii=False))
    prompt = prompt.replace("{{context}}", context_text)
    prompt = prompt.replace("{{question}}", request.question)
    return prompt


@app.post("/generate", response_model=LLMResponse)
async def generate(req: LLMRequest) -> LLMResponse:
    """Generate an answer to a clinical question given context documents."""
    with REQUEST_LATENCY.labels(endpoint="generate").time():
        try:
            if tokenizer is None or model is None:
                load_model()
            prompt = build_prompt(req)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.7,
                )
            answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Compute confidence: similarity between answer and context
            # We embed answer and each context using the retrieval embeddings to get a heuristic score
            context_texts = req.context if req.context else []
            if context_texts:
                context_embs = embed_texts(context_texts)
                answer_emb = embed_text(answer)
                sims = [cosine_similarity(answer_emb, c_emb) for c_emb in context_embs]
                confidence = float(np.clip(np.mean(sims), 0.0, 1.0))
            else:
                confidence = 0.2  # low confidence when no context provided
            # Determine citations: if doc_ids provided use them else 1..n
            if req.doc_ids:
                citations = req.doc_ids
            else:
                citations = list(range(1, len(req.context) + 1))
            REQUEST_COUNT.labels(endpoint="generate", method="POST", status="success").inc()
            return LLMResponse(answer=answer, confidence=confidence, citations=citations)
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="generate", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))