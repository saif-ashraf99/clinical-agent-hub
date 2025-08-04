"""Integration test across retrieval and orchestrator services.

This test exercises the retrieval service and orchestrator service together
using FastAPI's TestClient.  It stubs the call to the language model
to avoid loading large transformer models during the test run.  The
retrieval service automatically loads sample patients on startup, so
there is no need to explicitly index documents.  The orchestrator
service is configured to call the retrieval service via its internal
client and returns an answer, confidence and recommended action.
"""

from fastapi.testclient import TestClient
import pytest

from clinical_ai.services.retrieval_service import main as retrieval_main
from clinical_ai.services.orchestrator_service import main as orchestrator_main
from clinical_ai.common.models import LLMResponse


@pytest.fixture(scope="module")
def retrieval_client():
    """Fixture that yields a TestClient for the retrieval service."""
    client = TestClient(retrieval_main.app)
    yield client


@pytest.fixture(scope="module")
def orchestrator_client():
    """Fixture that yields a TestClient for the orchestrator service."""
    client = TestClient(orchestrator_main.app)
    yield client


def test_end_to_end(monkeypatch, retrieval_client, orchestrator_client):
    """End‑to‑end test that sends a chat request through the orchestrator.

    This test monkeypatches the call to the language model to avoid
    incurring the overhead of loading a transformer during testing.  It
    verifies that the orchestrator returns an answer with an action of
    `answer` and that the response structure includes a confidence score
    and no clarifying question when the mock model reports high
    confidence.
    """

    # Define a lightweight fake LLM call to avoid heavy model loading.
    async def fake_llm(question: str, context, doc_ids, patient_info, image_features):
        # For test purposes, answer depends on the presence of a symptom keyword.
        if "shortness" in question.lower():
            answer = "The symptoms suggest possible pneumonia."
        else:
            answer = "The condition is unclear; further evaluation is needed."
        # Return a high confidence value so that the orchestrator doesn't
        # trigger clarification or escalation logic.
        return LLMResponse(answer=answer, confidence=0.75, citations=doc_ids)

    # Patch the orchestrator's call_llm function with our fake implementation.
    monkeypatch.setattr(orchestrator_main, "call_llm", fake_llm)

    # Send a request through the orchestrator for a known patient and symptom.
    payload = {
        "patient_id": "patient_001",
        "question": "The patient complains of shortness of breath and chest pain.",
        "images": [],
    }
    response = orchestrator_client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    # The orchestrator should decide to answer, not clarify or
    # immediately escalate because the fake LLM reported high confidence.
    assert data["action"] == "answer"
    assert data["clarifying_question"] is None
    # Response must include a confidence metric and the answer text.
    assert isinstance(data.get("confidence"), float)
    assert "answer" in data and data["answer"]