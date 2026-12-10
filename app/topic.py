import json
from functools import lru_cache
from pathlib import Path

import joblib
from prometheus_client import Counter, Histogram

# embed - та же функция, что превращает вопрос в вектор при поиске
from app.search import embed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PREDICTIONS = Counter(
    "topic_predictions_total",
    "Number of topic predictions",
    ["topic"],
)

CONFIDENCE = Histogram(
    "topic_confidence",
    "Model confidence of topic predictions",
    buckets=[0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


@lru_cache
def load_model():
    return joblib.load(MODELS_DIR / "topic_classifier.joblib")


@lru_cache
def model_info() -> dict:
    return json.loads((MODELS_DIR / "topic_classifier.json").read_text(encoding="utf-8"))


def predict_topic(question: str) -> dict:
    model = load_model()
    vector = embed([question])  
    topic = str(model.predict(vector)[0]) 
    confidence = float(model.predict_proba(vector)[0].max())

    PREDICTIONS.labels(topic=topic).inc()
    CONFIDENCE.observe(confidence)

    return {
        "topic": topic,
        "confidence": round(confidence, 3),
        "model_version": model_info()["version"],
    }