"""Retrieval evaluation: does the right document show up in the top-k results?

eval/questions.jsonl holds lines like:
    {"question": "...", "expected_source": "airflow_basics.md"}
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_assistant.pipeline import RAGPipeline


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def evaluate_retrieval(pipeline: RAGPipeline, questions: list[dict], k: int = 4) -> dict:
    hits, rr, misses = 0, 0.0, []
    for q in questions:
        sources = [c.source for c, _ in pipeline.retrieve(q["question"], k)]
        if q["expected_source"] in sources:
            hits += 1
            rr += 1 / (sources.index(q["expected_source"]) + 1)
        else:
            misses.append(q["question"])
    n = len(questions) or 1
    return {
        "questions": len(questions),
        f"hit_rate@{k}": round(hits / n, 3),
        "mrr": round(rr / n, 3),
        "misses": misses,
    }
