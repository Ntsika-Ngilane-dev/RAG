import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import pymupdf
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from rag_assistant.config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    HANDBOOK_PATH,
)


@dataclass(frozen=True)
class HandbookChunk:
    text: str
    page: int
    index: int


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return non-empty page text with one-based PDF page numbers."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Handbook PDF not found: {pdf_path}")

    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = re.sub(r"[ \t]+\n", "\n", page.get_text("text")).strip()
            if text:
                pages.append((page_number, text))
    if not pages:
        raise ValueError(f"No extractable text found in handbook PDF: {pdf_path}")
    return pages


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into bounded overlapping chunks, preferring paragraph/sentence boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    normalized = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = max(
                normalized.rfind(". ", start, end),
                normalized.rfind("; ", start, end),
                normalized.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def make_chunks(pages: list[tuple[int, str]]) -> list[HandbookChunk]:
    chunks: list[HandbookChunk] = []
    for page_number, page_text in pages:
        for index, text in enumerate(split_text(page_text)):
            chunks.append(HandbookChunk(text=text, page=page_number, index=index))
    return chunks


def build_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def ingest_handbook(pdf_path: Path = HANDBOOK_PATH) -> int:
    pages = extract_pages(pdf_path)
    chunks = make_chunks(pages)
    if not chunks:
        raise ValueError("The handbook produced no text chunks.")

    embedding_function = DefaultEmbeddingFunction()
    collection = build_collection()
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
    ids = [f"{file_hash}-p{chunk.page}-c{chunk.index}" for chunk in chunks]
    embeddings = embedding_function([chunk.text for chunk in chunks])
    collection.delete(where={"source": pdf_path.name})
    collection.upsert(
        ids=ids,
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {"page": chunk.page, "chunk": chunk.index, "source": pdf_path.name}
            for chunk in chunks
        ],
        embeddings=embeddings,
    )
    return len(chunks)
