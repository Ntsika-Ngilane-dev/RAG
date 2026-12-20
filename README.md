# Student Handbook Assistant

A retrieval-augmented question-answering API for the supplied March 2026 Fullstack AI Engineer Bootcamp handbook. It extracts PDF text page by page, chunks it, embeds each chunk with ChromaDB's default `all-MiniLM-L6-v2` embedding function, and persists the vectors locally. By default, answers are generated with a local Ollama model using retrieved excerpts only; no paid API key is needed.

## Requirements

- Python 3.10+
- Ollama for free local answer generation (or an OpenAI API key if you choose the paid provider)

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

The default `.env.example` uses Ollama. Install Ollama from [ollama.com](https://ollama.com), then download the lightweight default model:

```powershell
ollama pull qwen2.5:0.5b
```

Keep Ollama running while you use the assistant. The default `qwen2.5:0.5b` model is small and CPU-friendly, but smaller models can be less reliable than larger hosted models. The provided handbook PDF is used by default. Override `HANDBOOK_PATH` if it is stored elsewhere.

`TOP_K`, `MAX_COSINE_DISTANCE`, and `RELEVANCE_MARGIN` tune retrieval breadth; `CHUNK_SIZE` and `CHUNK_OVERLAP` tune the indexed text segments.

## Index the handbook

Run this after installing dependencies and whenever you replace or update the PDF:

```powershell
python ingest.py
```

The script extracts text from each page, creates overlapping chunks that retain their page number, embeds the chunks, and stores them in the persistent `chroma_db/` collection. The embedding model is downloaded the first time ChromaDB runs. `source` uses the one-based PDF page number (including the cover), not the handbook's printed folio.

## Run the API

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

Send a JSON request:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/ask `
  -ContentType "application/json" `
  -Body '{"question":"What is the attendance requirement?"}'
```

Example response:

```json
{
  "answer": "The handbook's attendance requirement is ...",
  "source": "Page 12"
}
```

If the relevant answer is not present in the retrieved handbook excerpts, the API responds with:

```json
{
  "answer": "I couldn't find that information in the handbook.",
  "source": ""
}
```

`question` must be a non-empty string of at most 2,000 characters. Invalid JSON or invalid fields return FastAPI's JSON `422` response. If the vector index is missing/empty or the local model service is unavailable, `/ask` returns a JSON error.

To use OpenAI instead, set `LLM_PROVIDER=openai` and configure `OPENAI_API_KEY` in `.env`. OpenAI API usage may incur charges.

Interactive API documentation is available at `http://localhost:8000/docs`.

## Tests and 10-question evaluation

Run the unit and API tests. To save a machine-readable JUnit report:

```powershell
python -m pytest -q --junitxml=test-results.xml
```

The test cases are in `tests/`; the latest saved run is `test-results.xml`.

`evaluation_questions.json` contains ten handbook-specific questions. Test the actual retriever and page citations without using the LLM:

```powershell
python evaluate.py --retrieval-only
```

This writes `evaluation_results.md` with retrieved handbook excerpts as answers and clearly labels that generation was not called. To evaluate generated answers, configure `OPENAI_API_KEY`, run the API, and call:

```powershell
python evaluate.py
```

The live evaluation calls `POST /ask` for each question and writes the question, returned source/page, and generated answer to `evaluation_results.md`.

## n8n

Use an HTTP Request node with method `POST`, the URL of the deployed/local API followed by `/ask`, JSON content type, and a body such as:

```json
{"question":"What is the attendance requirement?"}
```

The endpoint returns JSON and is ready to be called by n8n. For local n8n deployments, make sure the API host is reachable from the n8n container/network.
