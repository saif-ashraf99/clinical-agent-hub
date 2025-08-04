FROM python:3.10-slim

WORKDIR /app
COPY ../../.. /app
RUN apt-get update && apt-get install -y tesseract-ocr && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r clinical_ai/services/redaction_service/requirements.txt

ENV PYTHONPATH=/app/clinical_ai

EXPOSE 8004

CMD ["uvicorn", "clinical_ai.services.redaction_service.main:app", "--host", "0.0.0.0", "--port", "8004"]