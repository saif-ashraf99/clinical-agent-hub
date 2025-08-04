"""Unit tests for the orchestrator service."""

from fastapi.testclient import TestClient
import pytest

from clinical_ai.services.orchestrator_service import main as orchestrator
from clinical_ai.common.models import Document, LLMResponse


@pytest.fixture
def client():
    return TestClient(orchestrator.app)


def test_chat_answer(monkeypatch, client):
    # Stub retrieval to return one document for the patient
    async def fake_retrieval(question: str, k: int = 5):
        return [
            Document(id=0, title="patient_001", text="Evidence for chest pain", metadata={"patient_id": "patient_001"}, score=0.9)
        ]
    async def fake_llm(question: str, context, doc_ids, patient_info, image_features):
        return LLMResponse(answer="Likely acute coronary syndrome.", confidence=0.8, citations=[0])
    monkeypatch.setattr(orchestrator, "call_retrieval", fake_retrieval)
    monkeypatch.setattr(orchestrator, "call_llm", fake_llm)
    payload = {"patient_id": "patient_001", "question": "What is the diagnosis?", "images": []}
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["action"] == "answer"
    assert data["clarifying_question"] is None


def test_chat_escalate(monkeypatch, client):
    async def fake_retrieval(question: str, k: int = 5):
        return [
            Document(id=0, title="patient_001", text="Evidence for chest pain", metadata={"patient_id": "patient_001"}, score=0.9)
        ]
    async def fake_llm(question: str, context, doc_ids, patient_info, image_features):
        return LLMResponse(answer="Uncertain diagnosis.", confidence=0.2, citations=[0])
    monkeypatch.setattr(orchestrator, "call_retrieval", fake_retrieval)
    monkeypatch.setattr(orchestrator, "call_llm", fake_llm)
    payload = {"patient_id": "patient_001", "question": "What is the diagnosis?", "images": []}
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["action"] == "escalate"