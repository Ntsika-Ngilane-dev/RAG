import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HANDBOOK_PATH = Path(
    os.getenv(
        "HANDBOOK_PATH",
        str(PROJECT_ROOT / "March 2026 Fullstack AI Engineer Bootcamp handbook.pdf"),
    )
)
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", str(PROJECT_ROOT / "chroma_db")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "student_handbook")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_COSINE_DISTANCE = float(os.getenv("MAX_COSINE_DISTANCE", "0.65"))
RELEVANCE_MARGIN = float(os.getenv("RELEVANCE_MARGIN", "0.13"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
UNKNOWN_ANSWER = "I couldn't find that information in the handbook."
