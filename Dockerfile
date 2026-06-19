# File: Dockerfile
# Package Python environment into a container

FROM python:3.11-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY dashboard/ ./dashboard/

# Set environment variables (will be overridden by secrets)
ENV PYTHONUNBUFFERED=1

# Lambda expects a handler function
CMD ["lambda_handler.handler"]

# For local testing:
# ENTRYPOINT ["python", "src/pipeline.py"]