"""Helper functions shared across services.

This module centralises operations such as loading prompt templates, computing
embeddings and measuring similarity.  Importing these helpers avoids
duplicating code between micro‑services.  The functions are designed to lazy
load heavy dependencies (e.g. transformer models) to keep service start‑up
lightweight.
"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from typing import List, Dict, Any

import numpy as np
from numpy.linalg import norm


@lru_cache(maxsize=2)
def load_prompt_template(name: str) -> Dict[str, Any]:
    """Load a prompt template from the JSON file in common/prompt_templates.

    Args:
        name: Base name of the template without `.json`.

    Returns:
        Parsed JSON as a dictionary.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "prompt_templates", f"{name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_sent_transformer = None
_sent_lock = threading.Lock()


def _get_sentence_transformer() -> Any:
    """Load a singleton instance of SentenceTransformer.

    Models are large; this function ensures only one copy is ever loaded into
    memory per process.  The model used here is intentionally small
    (e.g. `sentence-transformers/paraphrase-MiniLM-L6-v2`) to keep resource
    consumption modest.  Services may customise this by reading the
    `EMBEDDING_MODEL` environment variable.
    """
    global _sent_transformer
    if _sent_transformer is None:
        with _sent_lock:
            if _sent_transformer is None:
                from sentence_transformers import SentenceTransformer  # deferred import

                model_name = os.environ.get(
                    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-MiniLM-L6-v2"
                )
                _sent_transformer = SentenceTransformer(model_name)
    return _sent_transformer


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed multiple texts into vector space using the sentence transformer.

    Args:
        texts: List of strings to embed.

    Returns:
        2‑D numpy array of shape (len(texts), dim).
    """
    model = _get_sentence_transformer()
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings


def embed_text(text: str) -> np.ndarray:
    """Embed a single string into vector space.

    Returns a 1‑D numpy array.
    """
    return embed_texts([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in the range [-1, 1].
    """
    # Ensure 1‑D arrays
    a = a.flatten()
    b = b.flatten()
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-8))


def compute_uncertainty(confidence: float) -> float:
    """Convert a confidence score in [0, 1] into an uncertainty estimate.

    A simple transformation is used here (1 – confidence).  More sophisticated
    approaches (e.g. Monte Carlo dropout or entropy estimation) can be
    substituted without affecting the orchestrator’s API.

    Args:
        confidence: Confidence from the LLM service.

    Returns:
        Uncertainty in [0, 1].
    """
    return max(0.0, min(1.0, 1.0 - confidence))
