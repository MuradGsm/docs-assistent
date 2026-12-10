import json
from functools import lru_cache
from pathlib import Path

import joblib

from app.search import embed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@lru_cache
def load_model():
    return joblib.load(MODELS_DIR / "topic_classifier.joblib")


@lru_cache
def model_info() -> dict:
    return json.loads((MODELS_DIR / "topic_classifier.json").read_text(encoding="utf-8"))


def predict_topic(question: str) -> dict:
    model = load_model()
    vector = embed([question])
    topic = model.predict(vector)[0]  
    confidence = float(model.predict_proba(vector)[0].max())
    return {
        "topic": str(topic),
        "confidence": round(confidence, 3),
        "model_version": model_info()["version"],
    }