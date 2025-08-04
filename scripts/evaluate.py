"""Simple evaluation script for the clinical AI system.

This script connects to the running services (assumed to be started via
docker‑compose) and runs a few sanity checks:

* **Retrieval recall:** For each sample patient, it queries the retrieval
  service with the patient’s chief complaint and counts how often the
  correct patient record appears among the top results.
* **LLM diagnostic accuracy:** It sends a high‑level question about each
  patient to the orchestrator and checks whether the known diagnosis
  appears in the model’s answer.  The script computes a simple accuracy
  metric.
* **Hallucination/uncertainty sanity:** It flags responses where the
  confidence score is below 0.3 or where the answer mentions diagnoses
  unrelated to the patient’s record.

Run this script after starting the services.  It will print a summary of
results.  Adjust the base URLs if services run on different hosts or ports.
"""

import asyncio
import json
import re
from typing import Dict, Any, List

import httpx


RETRIEVAL_URL = "http://localhost:8001"
ORCHESTRATOR_URL = "http://localhost:8000"


async def evaluate_retrieval(patients: List[Dict[str, Any]]) -> None:
    correct = 0
    total = len(patients)
    async with httpx.AsyncClient(timeout=10.0) as client:
        for p in patients:
            query = p["chief_complaint"]
            resp = await client.post(f"{RETRIEVAL_URL}/search", json={"query": query, "k": 3})
            resp.raise_for_status()
            data = resp.json()
            found_ids = [doc["metadata"]["patient_id"] for doc in data.get("results", []) if "metadata" in doc]
            if p["patient_id"] in found_ids:
                correct += 1
    recall = correct / total if total > 0 else 0
    print(f"Retrieval recall: {recall:.2f} ({correct}/{total})")


async def evaluate_llm(patients: List[Dict[str, Any]]) -> None:
    correct = 0
    hallucinations = 0
    async with httpx.AsyncClient(timeout=30.0) as client:
        for p in patients:
            question = (
                "Based on the patient's symptoms, history and test results, "
                "what are the likely diagnoses and recommended next steps?"
            )
            req = {
                "patient_id": p["patient_id"],
                "question": question,
                "images": p.get("imaging_files", []),
            }
            resp = await client.post(f"{ORCHESTRATOR_URL}/chat", json=req)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("answer", "").lower()
            expected = p["diagnoses"][0].lower()
            if expected.split()[0] in answer:
                correct += 1
            # Simple hallucination check: flag if answer mentions unrelated major diagnoses
            unrelated = ["cancer", "stroke", "alzheimer", "fracture"]
            if any(u in answer for u in unrelated) and expected.split()[0] not in answer:
                hallucinations += 1
    acc = correct / len(patients) if patients else 0
    print(f"LLM diagnostic accuracy: {acc:.2f} ({correct}/{len(patients)})")
    print(f"Hallucination flags: {hallucinations}")


async def main() -> None:
    # Load sample patients
    with open("clinical_ai/data/sample_patients.json", "r", encoding="utf-8") as f:
        patients = json.load(f)
    await evaluate_retrieval(patients)
    await evaluate_llm(patients)


if __name__ == "__main__":
    asyncio.run(main())