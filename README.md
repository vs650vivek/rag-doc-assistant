# 📚 RAG Document Assistant

[![CI](https://github.com/vs650vivek/rag-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/vs650vivek/rag-doc-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Ollama-412991)

Ask questions about your own documents (Markdown, text, PDF) and get answers **grounded in those documents, with citations**. Retrieval-Augmented Generation (RAG) built from the ground up, without a heavy framework, so every step is visible and testable.

![Streamlit UI](docs/streamlit_ui.png)

## Features

- **Ingestion**: loads `.md`, `.txt` and `.pdf` (page-aware); heading-aware chunking with overlap, so every chunk knows its section
- **Three retrieval modes**:
  - `bm25`: keyword search implemented from scratch in NumPy (no model downloads)
  - `dense`: semantic search with `sentence-transformers` embeddings
  - `hybrid`: both, merged with **Reciprocal Rank Fusion**
- **Pluggable LLMs**: any **OpenAI-compatible API** (OpenAI, Groq, Together, OpenRouter, vLLM…), a local **Ollama** model, or a fully **offline extractive** mode that needs no LLM at all
- **Grounded prompting**: the model must answer only from context, cite `[n]`, and say "I couldn't find that" instead of guessing
- **Retrieval evaluation**: hit-rate@k and MRR on a labelled question set, run in CI
- **Three interfaces**: CLI, REST API (FastAPI) and chat UI (Streamlit); Dockerfile included

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
      A[PDF / MD / TXT] --> B[Loader] --> C[Heading-aware chunker]
      C --> D[BM25 index]
      C --> E[Embeddings]
    end
    Q[Question] --> R{Retriever<br/>bm25 / dense / hybrid RRF}
    D --> R
    E --> R
    R --> P[Prompt with numbered context]
    P --> L{Generator<br/>OpenAI-compatible / Ollama / extractive}
    L --> ANS[Answer + citations]
```

## Quickstart

```bash
git clone https://github.com/vs650vivek/rag-doc-assistant.git
cd rag-doc-assistant
pip install -e ".[dev,ui]"

rag index sample_docs
rag ask "How can I reduce Snowflake costs?"
rag eval eval/questions.jsonl -k 1
```

Example (offline extractive mode):

```
$ rag ask "Should I pass DataFrames between Airflow tasks using XCom?"

XComs are stored in the Airflow metadata database. [1] Passing large DataFrames through XCom
slows the scheduler and can bloat the database. [1] Write intermediate data to object storage
such as S3 or to a staging folder in Parquet format, and pass only the file path or key through XCom. [1]

Sources:
  [1] airflow_best_practices.md § Keep XComs small
  ...
```

### Use a real LLM

```bash
# OpenAI or any OpenAI-compatible provider
export LLM_API_KEY=sk-...  LLM_MODEL=gpt-4o-mini
# or free & local with Ollama
ollama pull llama3.2 && export LLM_PROVIDER=ollama
```

### Semantic / hybrid search

```bash
pip install -e ".[dense]"
rag index sample_docs --mode hybrid
```

### Chat UI and API

```bash
streamlit run app.py                                         # upload your own files in the sidebar
DOCS_DIR=sample_docs uvicorn rag_assistant.api:app --reload  # http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is a catch-all domain?"}'
```

## Evaluation

`eval/questions.jsonl` contains 16 questions labelled with the document that answers them. On the sample docs BM25 retrieval reaches **hit-rate@1 = 1.0 and MRR = 1.0**. The set is small and the documents are distinct, so treat this as a regression test (CI fails if retrieval breaks) rather than a benchmark. Add your own questions when you index your own documents.

## Project structure

```
src/rag_assistant/
├── documents.py   # loaders (md/txt/pdf) + heading-aware chunking
├── retrieval.py   # BM25 from scratch, dense retriever, reciprocal rank fusion
├── llm.py         # prompt, OpenAI-compatible / Ollama / extractive generators
├── pipeline.py    # index, save/load, retrieve, ask
├── evaluation.py  # hit-rate@k, MRR
├── api.py         # FastAPI: /ask, /reindex, /health
└── cli.py         # `rag` command
app.py             # Streamlit chat UI
sample_docs/       # original notes on Airflow, Snowflake, data quality, email deliverability
tests/             # 14 tests (LLM calls mocked)
```

---

Built by **[Vivek Verma](https://www.linkedin.com/in/vivek-verma-22567697/)**, Senior Data Engineer · [Portfolio](https://vs650vivek.github.io)

License: MIT
