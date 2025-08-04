# API Specifications

This document describes the HTTP endpoints exposed by each micro‑service in the Clinical Decision Support System.  All services are implemented with [FastAPI](https://fastapi.tiangolo.com/), respond with JSON by default and expose Prometheus metrics at `/metrics`.  Health checks are available at `/health`.

## Retrieval Service

The retrieval service indexes patient documents and supports full‑text search over the EHR corpus using a vector database (FAISS).  Documents are assigned numeric IDs during indexing.

### `POST /index`

Index one or more documents.  Accepts a JSON body containing a list of document objects.

Request body (array of documents):

```json
[
  {
    "id": 0,
    "title": "patient_001",
    "text": "Clinical summary for patient…",
    "metadata": { "patient_id": "patient_001", "source": "ehr" }
  },
  {
    "id": 1,
    "title": "journal_article",
    "text": "Relevant literature excerpt…",
    "metadata": { "source": "pubmed" }
  }
]
```

Response: `{"status": "indexed", "count": 2}`

### `POST /search`

Search the index for documents similar to the query.

Request body:

```json
{
  "query": "shortness of breath and chest pain",
  "k": 5
}
```

Response:

```json
{
  "results": [
    {
      "id": 0,
      "title": "patient_001",
      "text": "Clinical summary for patient…",
      "metadata": { "patient_id": "patient_001" },
      "score": 0.92
    },
    …
  ]
}
```

## LLM Service

The language model service hosts a generative model (e.g. Flan‑T5) and optional PEFT adapter.  It combines the question, retrieved context and structured patient data into a prompt and returns an answer, confidence and citation information.

### `POST /generate`

Generate an answer to a clinical question.

Request body:

```json
{
  "question": "What could explain acute dyspnoea and chest pain?",
  "context": [
    "The patient has a history of hypertension…",
    "Past imaging shows mild cardiomegaly…"
  ],
  "doc_ids": [0, 1],
  "patient_info": { "age": 65, "sex": "M", "medical_history": ["hypertension"] },
  "image_features": [0.12, -0.03, …]
}
```

Response:

```json
{
  "answer": "The presentation could indicate acute coronary syndrome. Immediate ECG and cardiac biomarkers are recommended.",
  "confidence": 0.74,
  "citations": [0, 1]
}
```

## Vision Service

Extracts high‑level semantic features from diagnostic images using a CLIP model.

### `POST /extract_features`

Upload an image and receive a vector of feature embeddings.

Request: multipart/form‑data with a single file field named `file`.

Response: `{"features": [0.0012, -0.045, …]}`

## Redaction Service

The redaction service provides two endpoints: one for text and one for images.  Both detect and redact personally identifiable information (PII).

### `POST /redact_text`

Detects and replaces PII in a plain text string.

Request body:

```json
{
  "text": "John Doe, SSN 123-45-6789, complains of chest pain."
}
```

Response:

```json
{
  "redacted_text": "[NAME] [NAME], SSN [SSN], complains of chest pain."
}
```

### `POST /redact_image`

Extracts text from an image via OCR and redacts any detected PII.  Accepts multipart/form‑data with a file field named `file`.

Response:

```json
{
  "redacted_text": "[PHONE] complains of chest pain."
}
```

## Orchestrator Service

The orchestrator orchestrates calls to the retrieval, vision and LLM services.  It determines whether to answer, ask a clarifying question or escalates to a clinician based on the language model’s confidence.

### `POST /chat`

Handle a clinical question for a specific patient.

Request body:

```json
{
  "patient_id": "patient_001",
  "question": "The patient presents with shortness of breath and chest pain. What is the likely cause?",
  "images": ["chest_xray.png"]
}
```

Response:

```json
{
  "answer": "The symptoms and imaging suggest possible pneumonia. Initiate antibiotics and arrange follow‑up.",
  "confidence": 0.71,
  "action": "answer",
  "evidence": [
    {
      "id": 0,
      "title": "patient_001",
      "text": "Clinical summary…",
      "metadata": { "patient_id": "patient_001" },
      "score": 0.92
    }
  ],
  "clarifying_question": null
}
```

### `POST /feedback`

Clinicians can submit feedback on model outputs to guide future fine‑tuning.

Request body:

```json
{
  "chat_id": "session‑123",
  "feedback": "The recommendation should emphasise the risk of pulmonary embolism.",
  "rating": 3
}
```

Response: `{"status": "received", "timestamp": "2025-08-04T12:34:56.789Z"}`

This feedback is written to a `feedback.jsonl` file on disk for later review by developers and clinicians.  The orchestrator logs all chat sessions and decisions in `logs/audit.log`.