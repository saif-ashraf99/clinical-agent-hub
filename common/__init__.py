"""Common utilities and shared data structures.

This package centralises Pydantic models, helper functions and prompt templates
that are reused across micro‑services.  Each service adds the repository root
to its `PYTHONPATH` so that these modules can be imported directly.
"""

from .models import (  # noqa: F401
    PatientRecord,
    Document,
    SearchRequest,
    SearchResult,
    LLMRequest,
    LLMResponse,
    OrchestratorRequest,
    OrchestratorResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from .utils import (  # noqa: F401
    load_prompt_template,
    embed_texts,
    embed_text,
    cosine_similarity,
    compute_uncertainty,
)