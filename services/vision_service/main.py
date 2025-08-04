"""Vision micro‑service.

This service provides an API to extract semantic feature vectors from
diagnostic images using a vision–language model.  The resulting vectors can
be consumed by the retrieval and LLM services as additional context for
retrieval‑augmented generation.
"""

import io
import os
from typing import List, Dict

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from PIL import Image

import torch
from transformers import CLIPModel, CLIPProcessor


REQUEST_COUNT = Counter(
    "vision_requests_total",
    "Total number of requests to the vision service",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "vision_request_latency_seconds",
    "Request latency for the vision service",
    ["endpoint"],
)

app = FastAPI(title="Vision Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globals for the model and processor
clip_model = None
clip_processor = None


def load_clip_model() -> None:
    """Load the CLIP model and processor."""
    global clip_model, clip_processor
    if clip_model is not None:
        return
    model_name = os.environ.get("VISION_MODEL_NAME", "openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained(model_name)
    clip_model = CLIPModel.from_pretrained(model_name)
    clip_model.eval()


@app.on_event("startup")
async def startup_event() -> None:
    load_clip_model()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


class FeatureResponse(BaseModel):
    features: List[float]


@app.post("/extract_features", response_model=FeatureResponse)
async def extract_features(file: UploadFile = File(...)) -> FeatureResponse:
    """Extract a feature vector from an uploaded image.

    Accepts common image formats and returns a 512‑dimensional feature vector.
    """
    with REQUEST_LATENCY.labels(endpoint="extract_features").time():
        try:
            if clip_model is None:
                load_clip_model()
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            inputs = clip_processor(images=image, return_tensors="pt")
            with torch.no_grad():
                image_features = clip_model.get_image_features(**inputs)
                # Normalize the embeddings
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                vec = image_features[0].cpu().numpy().astype(float)
            REQUEST_COUNT.labels(endpoint="extract_features", method="POST", status="success").inc()
            return FeatureResponse(features=vec.tolist())
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="extract_features", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))