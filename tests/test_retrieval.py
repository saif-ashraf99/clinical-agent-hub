"""Unit tests for the retrieval service."""

from fastapi.testclient import TestClient
import numpy as np

from clinical_ai.services.retrieval_service.main import app, state


def test_search_returns_results() -> None:
    client = TestClient(app)
    # Perform a simple search; since the index is built on startup this should return results
    response = client.post("/search", json={"query": "chest pain", "k": 2})
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) > 0
    # Scores should be floats between -1 and 1
    for doc in data["results"]:
        score = doc.get("score")
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0


def test_add_documents() -> None:
    client = TestClient(app)
    # Add a new document and then search for it
    payload = {
        "documents": [
            {"id": -1, "title": "doc123", "text": "Patient complains of headache and nausea.", "metadata": {"patient_id": "new_patient"}},
        ]
    }
    r = client.post("/index", json=payload)
    assert r.status_code == 200
    # Now search for "headache"; we expect at least one result referencing our new doc
    r2 = client.post("/search", json={"query": "headache", "k": 3})
    assert r2.status_code == 200
    res = r2.json()["results"]
    assert any(doc["title"] == "doc123" for doc in res)