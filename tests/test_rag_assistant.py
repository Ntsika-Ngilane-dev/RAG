from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx
from fastapi.testclient import TestClient
from openai import APIError

from rag_assistant.api import create_app
from rag_assistant.config import MAX_COSINE_DISTANCE, UNKNOWN_ANSWER
from rag_assistant.ingestion import make_chunks, split_text
from rag_assistant.service import RAGService
import rag_assistant.service as rag_service_module


class FakeEmbeddingFunction:
    def __call__(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeCollection:
    def __init__(self, documents=None, metadatas=None, distances=None):
        self.documents = documents or []
        self.metadatas = metadatas or []
        self.distances = distances or []

    def count(self):
        return len(self.documents)

    def query(self, **_kwargs):
        return {
            "documents": [self.documents],
            "metadatas": [self.metadatas],
            "distances": [self.distances],
        }


def service_for(documents, metadatas, distances, answer="Handbook answer."):
    return RAGService(
        answer_generator=lambda _question, _context: answer,
        collection=FakeCollection(documents, metadatas, distances),
        embedding_function=FakeEmbeddingFunction(),
    )


def test_split_text_creates_bounded_overlapping_chunks():
    text = "Sentence one. " * 40

    chunks = split_text(text, chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    shared_overlap = max(
        (
            size
            for size in range(1, min(len(chunks[0]), len(chunks[1])) + 1)
            if chunks[0].endswith(chunks[1][:size])
        ),
        default=0,
    )
    assert shared_overlap >= 10


def test_make_chunks_preserves_source_page():
    chunks = make_chunks([(7, "Handbook content."), (8, "More content.")])

    assert [(chunk.page, chunk.index) for chunk in chunks] == [(7, 0), (8, 0)]


def test_missing_pdf_reports_clear_error(tmp_path: Path):
    from rag_assistant.ingestion import extract_pages

    with pytest.raises(FileNotFoundError, match="Handbook PDF not found"):
        extract_pages(tmp_path / "missing.pdf")


def test_relevant_handbook_context_is_sent_to_generator_and_cited():
    captured = {}

    def answer_generator(question, context):
        captured["question"] = question
        captured["context"] = context
        return "Attendance is required."

    service = RAGService(
        answer_generator=answer_generator,
        collection=FakeCollection(
            ["Attendance expectations are listed here."],
            [{"page": 12, "source": "handbook.pdf"}],
            [MAX_COSINE_DISTANCE / 2],
        ),
        embedding_function=FakeEmbeddingFunction(),
    )

    result = service.ask("What are the attendance expectations?")

    assert result == {"answer": "Attendance is required.", "source": "Page 12"}
    assert captured["question"] == "What are the attendance expectations?"
    assert "[Page 12] Attendance expectations" in captured["context"]


def test_unrelated_results_return_unknown_without_calling_llm():
    def should_not_run(*_args):
        raise AssertionError("LLM must not be called for irrelevant results")

    service = RAGService(
        answer_generator=should_not_run,
        collection=FakeCollection(
            ["A distant, unrelated handbook passage."],
            [{"page": 4}],
            [MAX_COSINE_DISTANCE + 0.1],
        ),
        embedding_function=FakeEmbeddingFunction(),
    )

    assert service.ask("Question outside the handbook") == {
        "answer": UNKNOWN_ANSWER,
        "source": "",
    }


def test_context_and_source_exclude_weaker_matches():
    captured = {}

    def answer_generator(_question, context):
        captured["context"] = context
        return "Supported answer."

    service = RAGService(
        answer_generator=answer_generator,
        collection=FakeCollection(
            ["Relevant passage.", "Weaker unrelated passage."],
            [{"page": 5}, {"page": 20}],
            [0.2, 0.5],
        ),
        embedding_function=FakeEmbeddingFunction(),
    )

    result = service.ask("Question about relevant content?")

    assert result == {"answer": "Supported answer.", "source": "Page 5"}
    assert "Weaker unrelated passage." not in captured["context"]


def test_model_can_decline_when_context_does_not_contain_answer():
    service = service_for(
        ["A relevant general section without the requested detail."],
        [{"page": 9}],
        [0.2],
        answer=UNKNOWN_ANSWER,
    )

    assert service.ask("What exact detail is specified?") == {
        "answer": UNKNOWN_ANSWER,
        "source": "",
    }


def test_generate_answer_uses_local_ollama_without_paid_api_key(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **options: (
                        captured.update(options)
                        or SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="Local answer.")
                                )
                            ]
                        )
                    )
                )
            )

    monkeypatch.setattr(rag_service_module, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(rag_service_module, "OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setattr(rag_service_module, "OLLAMA_MODEL", "qwen2.5:0.5b")
    monkeypatch.setattr(rag_service_module, "OPENAI_API_KEY", None)
    monkeypatch.setattr(rag_service_module, "OpenAI", FakeOpenAI)

    answer = rag_service_module.generate_answer("Question?", "Handbook context.")

    assert answer == "Local answer."
    assert captured["base_url"] == "http://localhost:11434/v1"
    assert captured["model"] == "qwen2.5:0.5b"


def test_api_accepts_json_question_and_returns_json_source():
    client = TestClient(create_app(service_for(
        ["Attendance policy text."],
        [{"page": 12}],
        [0.2],
    )))

    response = client.post("/ask", json={"question": "What is attendance?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Handbook answer.",
        "source": "Page 12",
    }


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "  "}])
def test_api_rejects_missing_or_blank_question(payload):
    client = TestClient(create_app(service_for([], [], [])))

    response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")


def test_api_reports_empty_index_as_json_error():
    client = TestClient(create_app(service_for([], [], [])))

    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The handbook index is empty. Run `python ingest.py` first."
    )


def test_api_reports_llm_provider_failure_as_json_error():
    def fail_with_provider_error(_question, _context):
        raise APIError(
            message="provider unavailable",
            request=httpx.Request("GET", "https://api.openai.com/v1/chat/completions"),
            body=None,
        )

    client = TestClient(create_app(
        RAGService(
            answer_generator=fail_with_provider_error,
            collection=FakeCollection(
                ["Handbook passage."],
                [{"page": 2}],
                [0.2],
            ),
            embedding_function=FakeEmbeddingFunction(),
        )
    ))

    response = client.post("/ask", json={"question": "Question?"})

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The answer service is temporarily unavailable."
    )
