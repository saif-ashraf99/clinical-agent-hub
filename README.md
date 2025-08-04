# Clinical Decision Support System (CDSS) for Triage and Personalized Treatment

This repository contains a prototype implementation of a **clinical decision support system (CDSS)** designed to assist clinicians and patients with triage, diagnosis and personalized treatment recommendations.  The system is built as a collection of modular micro‑services communicating over HTTP and packaged in Docker containers.  It combines retrieval‑augmented generation (RAG) with structured patient records, diagnostic imaging and domain‑specific prompt templates to provide evidence‑based recommendations while remaining transparent and deferential to clinicians.

## Overview

The CDSS is composed of five core services:

| Service            | Responsibilities                                                                       |
|--------------------|----------------------------------------------------------------------------------------|
| **Retrieval Service**    | Loads structured electronic health record (EHR) data into a FAISS vector index, computes embeddings using `SentenceTransformer`, and exposes search APIs for retrieving relevant patient history and literature. |
| **LLM Service**         | Hosts a small generative model (Flan‑T5) with optional LoRA fine tuning via PEFT.  It accepts a question and a list of retrieved documents and returns an answer along with an uncertainty score. |
| **Vision Service**       | Uses a CLIP model to extract semantic feature vectors from diagnostic images.  These vectors can be incorporated into the RAG pipeline to augment textual context. |
| **Redaction Service**    | Performs OCR on uploaded documents or images using Tesseract and applies simple rule‑based and LLM‑assisted checks to detect and redact personally identifiable information (PII). |
| **Orchestrator Service** | Coordinates the workflow across all services: retrieves context, fuses image features, calls the LLM, computes uncertainty, asks clarifying questions when necessary and escalates cases to a clinician when risk is high.  It also logs all decisions for auditability and collects feedback from clinicians for continual improvement. |

Each service is implemented using **FastAPI** and can be deployed separately.  A **docker‑compose** file at the project root spins up all services along with supporting infrastructure such as a FAISS index and a monitoring endpoint.  Continuous integration (CI) and continuous deployment (CD) is configured through GitHub Actions to run unit and integration tests, build Docker images and optionally push them to a registry.

### Key Features

* **Retrieval‑augmented generation:**  External knowledge and patient history are loaded into a vector database and queried at run time to ground the language model’s responses.  RAG has been shown to improve clinical decision support systems by providing more informed and context‑aware recommendations【926991553082646†L134-L154】.
* **Uncertainty‑aware dialogue:**  The orchestrator computes simple confidence metrics (e.g. cosine similarity between the query and retrieved contexts) and triggers clarifying questions or escalation when the score falls below a configurable threshold.  Emerging research demonstrates that explicitly modelling diagnostic uncertainty improves reliability and explainability【871462470176008†L52-L68】.
* **Human‑in‑the‑loop and harm‑reduction strategies:**  Responses are always prefaced with reminders that the system is an assistive tool.  Clinicians can override recommendations and provide feedback through a dedicated API.  Harm reduction literature stresses the need for human oversight and mandatory verification when deploying LLMs in high‑stakes settings【545477952046749†L155-L170】.
* **Privacy‑preserving and compliant:**  Before storing or processing any document, the redaction service removes personally identifiable information using OCR and heuristics.  The system advocates for privacy‑preserving, locally deployed models, synthetic data and differential privacy techniques to comply with HIPAA, GDPR and similar regulations【376098855211663†L129-L136】.  Sample code for federated learning and differential privacy is beyond the scope of this prototype but hooks have been provided.
* **Audit logging and monitoring:**  Every API call and model output is logged with a timestamp, user identifier and confidence score.  Prometheus metrics are exposed to monitor request rates, error counts and latency.  The orchestrator implements basic role‑based access control (RBAC) guards to restrict sensitive operations.
* **Extensible design:**  The micro‑service architecture facilitates adding new capabilities (e.g. laboratory result analysis, medication reconciliation) or swapping out models (e.g. replacing Flan‑T5 with a larger GPT variant) without disrupting the system.  Prompt templates live in JSON files under `common/prompt_templates` and can be updated without code changes.

## Folder Structure

```
clinical_ai/
├── data/                    # Sample data to bootstrap the system
│   ├── sample_patients.json     # Synthetic EHR records (structured and free‑text)
│   └── sample_images/          # Placeholder diagnostic images
├── common/
│   ├── __init__.py
│   ├── models.py               # Shared Pydantic models and dataclasses
│   ├── utils.py                # Helper functions (embedding, similarity)
│   └── prompt_templates/
│       └── example_prompts.json # Example RAG prompt template
├── services/
│   ├── retrieval_service/
│   │   ├── main.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   ├── llm_service/
│   │   ├── main.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   ├── vision_service/
│   │   ├── main.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   ├── redaction_service/
│   │   ├── main.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── orchestrator_service/
│       ├── main.py
│       ├── requirements.txt
│       └── Dockerfile
├── scripts/
│   ├── load_data.py            # Populate the FAISS index from sample data
│   └── evaluate.py             # Evaluate retrieval/generation and perform hallucination sanity checks
├── tests/
│   ├── test_retrieval.py       # Unit tests for the retrieval service
│   ├── test_llm.py             # Unit tests for the LLM service
│   ├── test_orchestrator.py    # Unit tests for orchestrator logic
│   └── integration_test.py     # End‑to‑end tests across services
├── docs/
│   └── api_spec.md          # Detailed descriptions of each service’s API
├── docker-compose.yml          # Orchestrates all services locally for development
├── .github/workflows/ci.yml    # CI pipeline for automated testing and build
└── logs/                       # Audit logs (generated at runtime)
```

## Running Locally

1. **Prerequisites:** Install Docker and Docker Compose.
2. **Clone the repository** and navigate into the `clinical_ai` directory.
3. **Build and start all services** using Docker Compose:

   ```bash
   docker compose up --build
   ```

4. The services will be exposed on the following default ports:

   | Service            | Port |
   |--------------------|------|
   | Retrieval          | 8001 |
   | LLM                | 8002 |
   | Vision             | 8003 |
   | Redaction          | 8004 |
   | Orchestrator       | 8000 |

   A Prometheus metrics endpoint is available under `/<service>/metrics` for each service, and a basic health check can be performed via `/<service>/health`.

5. **Use the orchestrator API** at `http://localhost:8000/chat` to ask a question.  A typical request body is:

   ```json
   {
     "patient_id": "patient_001",
     "question": "The patient presents with shortness of breath and chest pain. What could be the diagnosis and recommended next steps?",
     "images": []
   }
   ```

   The response includes the system’s answer, a confidence score, the list of evidence documents and an `action` field indicating whether a clarifying question or clinician escalation is required.

## Safety Considerations

The system is designed as an **assistive tool** and should *never* replace clinical judgement.  High‑impact tasks such as determining triage level or diagnosis are considered high‑risk under the EU Artificial Intelligence Act【361934457418565†L825-L831】.  Therefore:

* **Clinician oversight is mandatory.**  Recommendations produced by the LLM must be reviewed and approved by a licensed clinician before any clinical action is taken.  The system does not autonomously prescribe medications or make final decisions.
* **Transparent provenance:**  Each answer links back to the retrieved passages used for generation.  This traceability fosters trust and allows clinicians to verify the evidence themselves【926991553082646†L447-L454】.
* **Privacy‑preserving by design:**  All data are deidentified prior to ingestion and processing.  The redaction service removes PII using OCR and rule‑based detectors.  The system encourages the use of locally deployed models, synthetic data and differential privacy to minimize exposure of sensitive information【376098855211663†L129-L136】.
* **Harm reduction:**  The orchestration logic follows harm reduction principles: it asks clarifying questions when uncertainty is high, escalates to a human when risk is significant and logs every decision for auditability【545477952046749†L155-L170】.  Bias‑aware workflows and critical health literacy for patients are promoted throughout the conversation.

## Limitations & Future Work

This prototype is a starting point for building more capable clinical decision support systems.  The models included are small and not tuned for any specific medical domain.  Integrating larger reasoning models, domain‑specific ontologies, and high‑quality labelled datasets would improve performance.  Additionally, formal methods for uncertainty estimation, hallucination detection and bias mitigation remain active research topics.  As new guidance emerges, the system can be adapted to stay compliant with evolving regulations and best practices.
