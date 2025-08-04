"""Shared Pydantic models for request and response payloads.

The definitions here are used across services to ensure consistent data
exchange.  They are intentionally concise; individual services may extend
them locally if additional fields are required.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class PatientRecord(BaseModel):
    """Representation of a patient’s structured and unstructured data."""

    patient_id: str
    demographics: Dict[str, Any]
    chief_complaint: str
    history: str
    vital_signs: Dict[str, Any]
    lab_results: Dict[str, Any]
    diagnoses: List[str]
    treatments: List[str]
    notes: str
    imaging_files: List[str] = []


class Document(BaseModel):
    """A lightweight representation of a retrieved document segment."""

    id: int
    title: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: Optional[float] = None


class SearchRequest(BaseModel):
    """Request payload for retrieval operations."""

    query: str
    k: int = 5


class SearchResult(BaseModel):
    """Response payload containing retrieved documents."""

    query: str
    results: List[Document]


class LLMRequest(BaseModel):
    """Request to the LLM service."""

    question: str
    context: List[str] = Field(default_factory=list)
    doc_ids: Optional[List[int]] = None
    patient_info: Optional[Dict[str, Any]] = None
    image_features: Optional[List[float]] = None


class LLMResponse(BaseModel):
    """Response from the LLM service."""

    answer: str
    confidence: float
    citations: List[int] = Field(default_factory=list)


class OrchestratorRequest(BaseModel):
    """Payload accepted by the orchestrator’s /chat endpoint."""

    patient_id: str
    question: str
    images: Optional[List[str]] = None  # paths or base64 strings


class OrchestratorResponse(BaseModel):
    """Structured response from the orchestrator."""

    answer: str
    confidence: float
    action: str  # "answer", "clarify", or "escalate"
    evidence: List[Document]
    clarifying_question: Optional[str] = None


class FeedbackRequest(BaseModel):
    """Clinician feedback input."""

    patient_id: str
    question: str
    model_answer: str
    correct_answer: str
    rating: int = Field(ge=1, le=5)
    comments: Optional[str] = None


class FeedbackResponse(BaseModel):
    """Acknowledgement of feedback."""

    message: str
