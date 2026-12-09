import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MIN_SCORE = 0.2


@lru_cache
def get_model() -> TextEmbedding:
    return TextEmbedding(MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(get_model().embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def load_chunks() -> list[dict]:
    chunks = []
    for path in DATA_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                chunks.append({"source": path.name, "text": paragraph.strip()})
    return chunks


@lru_cache(maxsize=1)
def embed_chunks(texts: tuple[str, ...]) -> np.ndarray:
    return embed(list(texts))

def search(question: str, limit: int = 3) -> list[dict]:
    chunks = load_chunks()
    if not chunks:
        return []
    texts = tuple(c["text"] for c in chunks)
    scores = embed_chunks(texts) @ embed([question])[0]
    results = [
        {**chunk, "score": round(float(score), 3)}
        for chunk, score in zip(chunks, scores)
        if score >= MIN_SCORE
    ]
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:limit]