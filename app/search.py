import re
from pathlib import Path

DATA_DİR = Path(__file__).resolve().parent.parent / "data"

def tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}

def load_chunks() -> list[dict]:
    chunks = []
    for path in DATA_DİR.glob("*.md"):
        text =path.read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                chunks.append({"source": path.name, "text": paragraph.strip()})
    return chunks


def search(question: str, limit: int = 3) -> list[dict]:
    words = tokenize(question)
    results = []
    for chunk in load_chunks():
        score = len(words & tokenize(chunk["text"]))
        if score > 0:
            results.append({**chunk, "score": score})
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:limit]