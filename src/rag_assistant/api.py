"""REST API.

    DOCS_DIR=sample_docs uvicorn rag_assistant.api:app --reload
    open http://localhost:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_assistant.pipeline import RAGPipeline

state: dict = {}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          examples=["How can I reduce Snowflake costs?"])
    k: int = Field(4, ge=1, le=10)


class ReindexRequest(BaseModel):
    folder: str | None = None


def _build(folder: str) -> RAGPipeline:
    return RAGPipeline.from_folder(folder, mode=os.getenv("RETRIEVAL_MODE", "bm25"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    folder = os.getenv("DOCS_DIR", "sample_docs")
    if Path(folder).exists():
        state["pipeline"], state["folder"] = _build(folder), folder
    yield
    state.clear()


app = FastAPI(title="RAG Document Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    pipe = state.get("pipeline")
    return {
        "status": "ok",
        "indexed_chunks": len(pipe.chunks) if pipe else 0,
        "generator": pipe.generator.name if pipe else None,
        "retrieval_mode": pipe.mode if pipe else None,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    pipe = state.get("pipeline")
    if pipe is None:
        raise HTTPException(503, "No documents indexed. Set DOCS_DIR or call POST /reindex.")
    return pipe.ask(req.question, req.k).to_dict()


@app.post("/reindex")
def reindex(req: ReindexRequest) -> dict:
    folder = req.folder or state.get("folder") or os.getenv("DOCS_DIR", "sample_docs")
    if not Path(folder).is_dir():
        raise HTTPException(400, f"Folder not found: {folder}")
    state["pipeline"], state["folder"] = _build(folder), folder
    return {"indexed_chunks": len(state["pipeline"].chunks), "folder": folder}
