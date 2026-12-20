import argparse
import json
from pathlib import Path
import re

import httpx

from rag_assistant.service import RAGService


BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = BASE_DIR / "evaluation_questions.json"
RESULTS_PATH = BASE_DIR / "evaluation_results.md"
API_URL = "http://127.0.0.1:8000/ask"
MAX_EXCERPT_CHARS = 650


def redact_contact_details(text: str) -> str:
    text = re.sub(r"https?://\S+", "[link omitted]", text)
    text = re.sub(
        r"(?i)(meeting id|passcode)\s*:?\s*[0-9][0-9 ]*",
        r"\1: [omitted]",
        text,
    )
    return re.sub(
        r"(?is)Join Zoom Meeting:.*?(?=Virtual Graduation Day)",
        "Join Zoom Meeting: [details omitted] ",
        text,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Test retrieval and citations without calling the LLM.",
    )
    args = parser.parse_args()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    rows = []
    if args.retrieval_only:
        def retrieved_excerpt(_question: str, context: str) -> str:
            excerpt = redact_contact_details(context)
            if len(excerpt) > MAX_EXCERPT_CHARS:
                excerpt = excerpt[:MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + "..."
            return "Retrieved handbook excerpt: " + excerpt

        service = RAGService(
            answer_generator=retrieved_excerpt
        )
        for item in questions:
            result = service.ask(item["question"])
            rows.append((item, result))
        mode = (
            "Retrieval-only check against the persistent handbook index. "
            "Answers are retrieved excerpts; no LLM call was made."
        )
    else:
        with httpx.Client(timeout=120) as client:
            for item in questions:
                response = client.post(API_URL, json=item)
                response.raise_for_status()
                rows.append((item, response.json()))
        mode = "Live API evaluation; answers are returned by the configured LLM."

    report_rows = [
        f"## Question {index}\n\n"
        f"- **Question:** {item['question']}\n"
        f"- **Source/Page:** {result['source'] or 'Not found in handbook'}\n"
        f"- **Answer:** {result['answer']}\n"
        for index, (item, result) in enumerate(rows, start=1)
    ]

    RESULTS_PATH.write_text(
        "# Student Handbook Assistant - Evaluation Results\n\n"
        + f"> {mode}\n\n"
        + "\n".join(report_rows),
        encoding="utf-8",
    )
    print(f"Wrote {len(report_rows)} results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
