"""Answer generators.

- ``OpenAICompatibleLLM``: any OpenAI-compatible chat API (OpenAI, Groq, Together,
  OpenRouter, vLLM, LM Studio...). Configure with LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
- ``OllamaLLM``: a local model served by Ollama (free, private, offline).
- ``ExtractiveAnswerer``: no LLM at all. Picks the most relevant sentences from
  the retrieved chunks and cites them. Used as a fallback and in CI.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

import numpy as np
import requests

from rag_assistant.documents import Chunk
from rag_assistant.retrieval import BM25, tokenize

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the provided context.
Rules:
- Cite every fact with the bracketed number of the context it came from, e.g. [1] or [2][3].
- If the context does not contain the answer, say "I couldn't find that in the documents."
- Be concise: 2-5 sentences or a short list. Do not invent details."""

NOT_FOUND = "I couldn't find that in the documents."


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.citation})\n{c.text}" for i, c in enumerate(chunks, start=1))


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"},
    ]


class Generator(Protocol):
    name: str

    def generate(self, question: str, chunks: list[Chunk]) -> str: ...


class OpenAICompatibleLLM:
    name = "openai-compatible"

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: int = 60):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("Set LLM_API_KEY (or OPENAI_API_KEY) to use the OpenAI-compatible LLM")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": build_messages(question, chunks),
                  "temperature": 0.1},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class OllamaLLM:
    name = "ollama"

    def __init__(self, host: str | None = None, model: str | None = None, timeout: int = 120):
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.timeout = timeout

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        resp = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": build_messages(question, chunks),
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"(])")


class ExtractiveAnswerer:
    """Selects the sentences that best match the question and cites their chunks."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3, min_score: float = 1.0):
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        sentences: list[tuple[int, str]] = []
        scoring_texts: list[str] = []
        for ci, chunk in enumerate(chunks, start=1):
            for sent in _SENT_SPLIT.split(chunk.text):
                if len(sent.split()) >= 5:
                    sentences.append((ci, sent.strip()))
                    # the section heading gives each sentence its topic context
                    scoring_texts.append(f"{chunk.heading or ''} {sent}")
        if not sentences or not tokenize(question):
            return NOT_FOUND

        scores = BM25(scoring_texts).scores(question)
        # trust the retriever's ranking: sentences from top-ranked chunks get a boost
        scores = scores * np.array([1.0 / (1 + 0.15 * (ci - 1)) for ci, _ in sentences])
        top = [int(i) for i in np.argsort(-scores)[: self.max_sentences] if scores[i] >= self.min_score]
        if not top:
            return NOT_FOUND
        # keep original reading order for readability
        return " ".join(f"{sentences[i][1]} [{sentences[i][0]}]" for i in sorted(top))


def get_generator(provider: str | None = None) -> Generator:
    provider = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
    if provider == "auto":
        provider = "openai" if (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")) else "extractive"
    if provider == "openai":
        return OpenAICompatibleLLM()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "extractive":
        return ExtractiveAnswerer()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
