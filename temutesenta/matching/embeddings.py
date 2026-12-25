"""Local embeddings with sentence-transformers (free, runs on the laptop)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MAX_DESC_CHARS = 2000


def job_text(title: str, company: str, location: str | None, description: str) -> str:
    """Text that represents a job for embedding."""
    return f"{title} at {company}. {location or ''}\n{description[:MAX_DESC_CHARS]}"


class Embedder:
    """Lazy-loading wrapper; the model is downloaded once and cached by HF."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    @property
    def model(self) -> SentenceTransformer:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            return self._model

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Return L2-normalized embeddings (cosine similarity = dot product)."""
        if not texts:
            return []
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vecs]


def chunk_words(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    """Split long text into overlapping word chunks (the model reads ~256 tokens max)."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


def embed_document(embedder: Embedder, text: str) -> list[float]:
    """Embed a long document (a resume) as the normalized mean of its chunk embeddings."""
    vecs = embedder.embed(chunk_words(text))
    if not vecs:
        raise ValueError("empty document")
    mean = [sum(col) / len(vecs) for col in zip(*vecs, strict=True)]
    norm = sum(x * x for x in mean) ** 0.5 or 1.0
    return [x / norm for x in mean]
