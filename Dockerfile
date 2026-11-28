FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DOCS_DIR=/app/sample_docs
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY sample_docs ./sample_docs
EXPOSE 8000
# Pass LLM_API_KEY / LLM_MODEL (or LLM_PROVIDER=ollama + OLLAMA_HOST) at runtime
CMD ["uvicorn", "rag_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
