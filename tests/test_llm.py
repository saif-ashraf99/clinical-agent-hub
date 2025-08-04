"""Unit tests for the LLM service."""

from fastapi.testclient import TestClient

from clinical_ai.services.llm_service.main import app


def test_generate_response() -> None:
    client = TestClient(app)
    payload = {
        "question": "What is the most likely diagnosis?",
        "context": [
            "[1] Chief complaint: chest pain. History: hypertension. Notes: patient reports chest tightness.",
            "[2] Diagnoses: suspected acute coronary syndrome.",
        ],
        "doc_ids": [0, 1],
        "patient_info": {"age": 65, "sex": "male"},
    }
    response = client.post("/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["citations"] == [0, 1]