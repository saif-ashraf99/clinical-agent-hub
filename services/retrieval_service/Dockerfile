FROM python:3.10-slim

# Set a working directory in the container
WORKDIR /app

# Copy the entire repository into the container.  In production you would
# minimise the build context, but for this prototype copying everything
# simplifies access to the shared `clinical_ai` package and sample data.
COPY ../../.. /app

# Install dependencies specific to the retrieval service.  We rely on
# per‑service requirements files to keep the base image small.
RUN pip install --no-cache-dir -r clinical_ai/services/retrieval_service/requirements.txt

# Expose the port that the service will listen on (configurable via compose)
EXPOSE 8001

# Ensure Python can find the `clinical_ai` package when imported
ENV PYTHONPATH=/app/clinical_ai

# Define the default command to run the service
CMD ["uvicorn", "clinical_ai.services.retrieval_service.main:app", "--host", "0.0.0.0", "--port", "8001"]