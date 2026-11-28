"""The RAG pipeline: index documents once, then retrieve + generate for each question."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag_assistant.documents import Chunk, chunk_documents, load_documents
from rag_assistant.llm import Generator, get_generator
from rag_assistant.retrieval import BM25, DenseRetriever, reciprocal_rank_fusion

log = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]
    generator: str
    retrieval_mode: str
    latency_ms: int
    contexts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "contexts"}


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], mode: str = "bm25",
                 generator: Generator | None = None, embeddings: np.ndarray | None = None):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("mode must be bm25, dense or hybrid")
        self.chunks = chunks
        self.mode = mode
        self.generator = generator or get_generator()
        texts = [f"{c.heading or ''} {c.text}" for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseRetriever(texts, embeddings=embeddings) if mode != "bm25" else None

    # ---- building & persistence -------------------------------------------------------------
    @classmethod
    def from_folder(cls, folder: str | Path, chunk_words: int = 120, overlap_words: int = 30,
                    **kwargs) -> RAGPipeline:
        docs = load_documents(folder)
        chunks = chunk_documents(docs, chunk_words, overlap_words)
        log.info("Indexed %d documents into %d chunks", len(docs), len(chunks))
        return cls(chunks, **kwargs)

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(
            json.dumps({"mode": self.mode, "chunks": [c.to_dict() for c in self.chunks]}, indent=1)
        )
        if self.dense is not None:
            np.save(index_dir / "embeddings.npy", self.dense.embeddings)

    @classmethod
    def load(cls, index_dir: str | Path, **kwargs) -> RAGPipeline:
        index_dir = Path(index_dir)
        data = json.loads((index_dir / "chunks.json").read_text())
        chunks = [Chunk(**c) for c in data["chunks"]]
        emb_path = index_dir / "embeddings.npy"
        embeddings = np.load(emb_path) if emb_path.exists() else None
        kwargs.setdefault("mode", data.get("mode", "bm25"))
        return cls(chunks, embeddings=embeddings, **kwargs)

    # ---- query ------------------------------------------------------------------------------
    def retrieve(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            hits = self.bm25.search(question, k)
        elif self.mode == "dense":
            hits = self.dense.search(question, k)
        else:
            hits = reciprocal_rank_fusion(
                [self.bm25.search(question, k * 3), self.dense.search(question, k * 3)], top_n=k
            )
        return [(self.chunks[i], score) for i, score in hits]

    def ask(self, question: str, k: int = 4) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, k)
        chunks = [c for c, _ in hits]
        text = self.generator.generate(question, chunks) if chunks else (
            "I couldn't find that in the documents."
        )
        return Answer(
            question=question,
            answer=text,
            sources=[{"n": i, "citation": c.citation, "score": round(s, 4)}
                     for i, (c, s) in enumerate(hits, start=1)],
            generator=self.generator.name,
            retrieval_mode=self.mode,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            contexts=[c.text for c in chunks],
        )
