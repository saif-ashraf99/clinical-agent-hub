"""Retrieval micro‑service.

This service exposes endpoints for indexing and searching documents.  It uses a
SentenceTransformer model to embed both queries and documents and stores the
embeddings in a FAISS index for efficient approximate nearest neighbour search.

The service automatically loads a small set of synthetic patient records on
startup and creates a vector index.  Additional documents can be added via
`/index`.
"""

import json
import os
from typing import List, Dict

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from clinical_ai.common.models import SearchRequest, SearchResult, Document
from clinical_ai.common.utils import embed_texts

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "retrieval_requests_total",
    "Total number of requests to the retrieval service",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "retrieval_request_latency_seconds",
    "Request latency for the retrieval service",
    ["endpoint"],
)


app = FastAPI(title="Retrieval Service", version="0.1.0")

# Allow cross‑origin requests for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexState:
    """In‑memory state for the retrieval service."""

    def __init__(self) -> None:
        self.index = None  # faiss index
        self.dim = None
        self.documents: List[Document] = []

    def build_index(self, docs: List[Document], embeddings: np.ndarray) -> None:
        """Initialise the FAISS index with provided embeddings."""
        if len(docs) != embeddings.shape[0]:
            raise ValueError("Number of documents and embeddings must match")
        self.dim = embeddings.shape[1]
        # Use inner product for cosine similarity (embeddings are normalised)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings.astype(np.float32))
        self.documents = docs

    def add_documents(self, new_docs: List[Document], new_embeddings: np.ndarray) -> None:
        """Add new documents to the index."""
        if self.index is None:
            # Build a fresh index if none exists
            self.build_index(new_docs, new_embeddings)
        else:
            if new_embeddings.shape[1] != self.dim:
                raise ValueError("Embedding dimension mismatch")
            self.index.add(new_embeddings.astype(np.float32))
            # Update ids: existing docs keep their IDs; new docs get appended
            offset = len(self.documents)
            for i, doc in enumerate(new_docs):
                doc.id = offset + i
                self.documents.append(doc)


state = IndexState()


@app.on_event("startup")
async def startup_event() -> None:
    """Load sample patient data and build the initial index."""
    data_path = os.environ.get(
        "SAMPLE_DATA_PATH", os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_patients.json")
    )
    data_path = os.path.abspath(data_path)
    if not os.path.exists(data_path):
        raise RuntimeError(f"Sample data not found at {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        patients = json.load(f)
    docs: List[Document] = []
    texts: List[str] = []
    for idx, record in enumerate(patients):
        # Construct a flattened textual representation of the patient
        combined = (
            f"Chief complaint: {record['chief_complaint']}. "
            f"History: {record['history']}. "
            f"Notes: {record['notes']}. "
            f"Vital signs: {record['vital_signs']}. "
            f"Lab results: {record['lab_results']}. "
            f"Diagnoses: {record['diagnoses']}. "
            f"Treatments: {record['treatments']}."
        )
        doc = Document(id=idx, title=record["patient_id"], text=combined, metadata={"patient_id": record["patient_id"]})
        docs.append(doc)
        texts.append(combined)
    embeddings = embed_texts(texts)
    state.build_index(docs, embeddings)


@app.get("/health")
async def health() -> Dict[str, str]:
    """Basic health check."""
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(generate_latest(), media_type="text/plain")


@app.post("/search", response_model=SearchResult)
async def search(req: SearchRequest) -> SearchResult:
    """Search for relevant documents given a query.

    Returns the top‑k documents ranked by cosine similarity.
    """
    with REQUEST_LATENCY.labels(endpoint="search").time():
        try:
            query_vec = embed_texts([req.query])[0].astype(np.float32)
            if state.index is None:
                raise HTTPException(status_code=500, detail="Index not initialised")
            # Search top‑k nearest neighbours
            distances, indices = state.index.search(query_vec[None, :], req.k)
            results = []
            for score, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(state.documents):
                    continue
                doc = state.documents[idx]
                results.append(Document(id=doc.id, title=doc.title, text=doc.text, metadata=doc.metadata, score=float(score)))
            REQUEST_COUNT.labels(endpoint="search", method="POST", status="success").inc()
            return SearchResult(query=req.query, results=results)
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="search", method="POST", status="error").inc()
            raise HTTPException(status_code=500, detail=str(exc))


class IndexRequest(BaseModel):
    """Payload for adding new documents."""

    documents: List[Document]


@app.post("/index")
async def add_to_index(req: IndexRequest) -> Dict[str, str]:
    """Add new documents to the vector index."""
    try:
        texts = [d.text for d in req.documents]
        embeddings = embed_texts(texts)
        state.add_documents(req.documents, embeddings)
        return {"message": f"Added {len(req.documents)} documents"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))