FROM python:3.11-slim

# Set system-level python variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install curl for API health check queries
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements-ml.txt /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-ml.txt

# Copy the entire backend directory to /app/backend
COPY . /app/backend

# Set the working directory to the backend directory
WORKDIR /app/backend

# Expose API port
EXPOSE 8000

# Execute database migrations then start FastAPI server
CMD ["sh", "-c", "alembic upgrade head && uvicorn main:app --host 0.0.0.0 --port 8000"]
