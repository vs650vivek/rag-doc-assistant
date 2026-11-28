from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_assistant import api
from rag_assistant.documents import Document, chunk_documents, load_documents
from rag_assistant.evaluation import evaluate_retrieval, load_questions
from rag_assistant.llm import (
    NOT_FOUND,
    ExtractiveAnswerer,
    OpenAICompatibleLLM,
    build_messages,
    get_generator,
)
from rag_assistant.pipeline import RAGPipeline
from rag_assistant.retrieval import BM25, reciprocal_rank_fusion, tokenize

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "sample_docs"


@pytest.fixture(scope="module")
def pipe():
    return RAGPipeline.from_folder(DOCS, generator=ExtractiveAnswerer())


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The pipelines are retrying tasks") == ["pipeline", "retrying", "task"]


def test_chunking_keeps_headings_and_limits_size():
    text = "# Title\n\nshort para.\n\n## Long\n\n" + " ".join(f"w{i}" for i in range(300))
    chunks = chunk_documents([Document("x.md", text)], chunk_words=100, overlap_words=20)
    assert chunks[0].heading == "Title"
    long_chunks = [c for c in chunks if c.heading == "Long"]
    assert all(len(c.text.split()) <= 100 for c in long_chunks)
    assert len(long_chunks) == 4  # 300 words, step 80
    assert long_chunks[1].text.split()[0] == "w80"  # overlap of 20 words


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_documents([Document("x", "a b c")], chunk_words=10, overlap_words=10)


def test_bm25_ranks_relevant_doc_first():
    bm25 = BM25(["snowflake warehouse credits", "airflow dag retries", "email bounce rate"])
    assert bm25.search("how many credits does a warehouse use", k=1)[0][0] == 0
    assert bm25.search("unrelated zebra", k=3) == []


def test_rrf_merges_rankings():
    fused = reciprocal_rank_fusion([[(1, 9.0), (2, 5.0)], [(2, 0.9), (3, 0.5)]], top_n=3)
    assert fused[0][0] == 2


def test_retrieval_eval_on_sample_docs(pipe):
    report = evaluate_retrieval(pipe, load_questions(ROOT / "eval" / "questions.jsonl"), k=4)
    assert report["hit_rate@4"] >= 0.9


def test_answer_has_citations(pipe):
    ans = pipe.ask("What bounce rate is acceptable for outbound email?")
    assert "2 percent" in ans.answer
    assert "[1]" in ans.answer
    assert ans.sources[0]["citation"].startswith("email_deliverability.md")


def test_unanswerable_question(pipe):
    assert pipe.ask("Who won the cricket world cup?").answer == NOT_FOUND


def test_save_and_load_roundtrip(pipe, tmp_path):
    pipe.save(tmp_path)
    loaded = RAGPipeline.load(tmp_path, generator=ExtractiveAnswerer())
    q = "How do I warm up a new domain?"
    assert [c.chunk_id for c, _ in loaded.retrieve(q)] == [c.chunk_id for c, _ in pipe.retrieve(q)]


def test_openai_compatible_llm_request(monkeypatch, pipe):
    fake = MagicMock()
    fake.return_value.json.return_value = {"choices": [{"message": {"content": " Answer [1] "}}]}
    monkeypatch.setattr("rag_assistant.llm.requests.post", fake)
    llm = OpenAICompatibleLLM(base_url="https://example.test/v1", api_key="test", model="m")
    chunks = [c for c, _ in pipe.retrieve("snowflake costs")]
    assert llm.generate("snowflake costs?", chunks) == "Answer [1]"
    url = fake.call_args.args[0]
    body = fake.call_args.kwargs["json"]
    assert url == "https://example.test/v1/chat/completions"
    assert body["model"] == "m" and body["messages"][0]["role"] == "system"
    assert "[1] (snowflake_cost_optimization.md" in body["messages"][1]["content"]


def test_generator_selection(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_generator().name == "extractive"
    assert get_generator("ollama").name == "ollama"
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert get_generator().name == "openai-compatible"


def test_prompt_contains_rules():
    msgs = build_messages("q?", [])
    assert "ONLY the provided context" in msgs[0]["content"]


def test_load_documents_reads_markdown():
    docs = load_documents(DOCS)
    assert {d.source for d in docs} >= {"airflow_best_practices.md", "email_deliverability.md"}


def test_api(monkeypatch):
    monkeypatch.setenv("DOCS_DIR", str(DOCS))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with TestClient(api.app) as client:
        health = client.get("/health").json()
        assert health["indexed_chunks"] > 0 and health["generator"] == "extractive"
        res = client.post("/ask", json={"question": "What is a catch-all domain?"})
        assert res.status_code == 200
        assert res.json()["sources"][0]["citation"].startswith("email_deliverability.md")
        assert client.post("/ask", json={"question": "?"}).status_code == 422
        assert client.post("/reindex", json={"folder": "/nope"}).status_code == 400
