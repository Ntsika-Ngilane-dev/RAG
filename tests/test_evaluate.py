import json
import sys

import evaluate


def test_redact_contact_details_removes_links_and_zoom_credentials():
    text = (
        "Join Zoom Meeting: https://example.test/meeting "
        "Meeting ID: 123 4567 Passcode: 890123 Virtual Graduation Day: TBD"
    )

    redacted = evaluate.redact_contact_details(text)

    assert "https://" not in redacted
    assert "123 4567" not in redacted
    assert "890123" not in redacted
    assert "[details omitted]" in redacted


def test_retrieval_only_writes_question_source_and_answer(
    monkeypatch, tmp_path, capsys
):
    questions_path = tmp_path / "questions.json"
    results_path = tmp_path / "evaluation_results.md"
    questions_path.write_text(
        json.dumps([{"question": "When are live classes?"}]),
        encoding="utf-8",
    )

    class FakeRAGService:
        def __init__(self, answer_generator):
            self.answer_generator = answer_generator

        def ask(self, question):
            answer = self.answer_generator(question, "[Page 11] Schedule text.")
            return {"answer": answer, "source": "Page 11"}

    monkeypatch.setattr(evaluate, "RAGService", FakeRAGService)
    monkeypatch.setattr(evaluate, "QUESTIONS_PATH", questions_path)
    monkeypatch.setattr(evaluate, "RESULTS_PATH", results_path)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--retrieval-only"])

    evaluate.main()

    report = results_path.read_text(encoding="utf-8")
    assert "Retrieval-only check" in report
    assert "When are live classes?" in report
    assert "Page 11" in report
    assert "Retrieved handbook excerpt: [Page 11] Schedule text." in report
    assert "Wrote 1 results" in capsys.readouterr().out


def test_retrieval_only_truncates_long_excerpts(monkeypatch, tmp_path):
    questions_path = tmp_path / "questions.json"
    results_path = tmp_path / "evaluation_results.md"
    questions_path.write_text(
        json.dumps([{"question": "Summarize the handbook"}]),
        encoding="utf-8",
    )

    class FakeRAGService:
        def __init__(self, answer_generator):
            self.answer_generator = answer_generator

        def ask(self, question):
            answer = self.answer_generator(question, ("word " * 200).strip())
            return {"answer": answer, "source": "Page 1"}

    monkeypatch.setattr(evaluate, "RAGService", FakeRAGService)
    monkeypatch.setattr(evaluate, "QUESTIONS_PATH", questions_path)
    monkeypatch.setattr(evaluate, "RESULTS_PATH", results_path)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--retrieval-only"])

    evaluate.main()

    report = results_path.read_text(encoding="utf-8")
    answer = report.split("- **Answer:** ", maxsplit=1)[1].strip()
    assert answer.endswith("...")
    assert len(answer.rstrip()) <= len("Retrieved handbook excerpt: ") + (
        evaluate.MAX_EXCERPT_CHARS + 3
    )


def test_live_evaluation_posts_questions_and_saves_api_results(
    monkeypatch, tmp_path, capsys
):
    questions_path = tmp_path / "questions.json"
    results_path = tmp_path / "evaluation_results.md"
    questions = [
        {"question": "How much are the fees?"},
        {"question": "Where are classes held?"},
    ]
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    posted_questions = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"answer": "Answer from API.", "source": "Page 16"}

    class FakeClient:
        def __init__(self, timeout):
            assert timeout == 120

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def post(self, url, json):
            assert url == evaluate.API_URL
            posted_questions.append(json)
            return FakeResponse()

    monkeypatch.setattr(evaluate.httpx, "Client", FakeClient)
    monkeypatch.setattr(evaluate, "QUESTIONS_PATH", questions_path)
    monkeypatch.setattr(evaluate, "RESULTS_PATH", results_path)
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])

    evaluate.main()

    report = results_path.read_text(encoding="utf-8")
    assert posted_questions == questions
    assert "Live API evaluation" in report
    assert report.count("Answer from API.") == 2
    assert report.count("Page 16") == 2
    assert "Wrote 2 results" in capsys.readouterr().out
