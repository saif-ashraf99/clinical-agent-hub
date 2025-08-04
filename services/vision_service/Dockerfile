FROM python:3.10-slim

WORKDIR /app
COPY ../../.. /app
RUN pip install --no-cache-dir -r clinical_ai/services/vision_service/requirements.txt

ENV PYTHONPATH=/app/clinical_ai

EXPOSE 8003

CMD ["uvicorn", "clinical_ai.services.vision_service.main:app", "--host", "0.0.0.0", "--port", "8003"]