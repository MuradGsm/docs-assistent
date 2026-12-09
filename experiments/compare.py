import mlflow
import numpy as np
from fastembed import TextEmbedding

from app.search import load_chunks

MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
]
THRESHOLDS = [0.1, 0.2, 0.3, 0.4]

# вопрос -> с какого слова начинается нужный абзац (None = ответа нет)
QUESTIONS = [
    ("Кто перезапускает сломанные контейнеры?", "Deployment"),
    ("Где хранить пароли?", "Secret"),
    ("Как открыть доступ к приложению снаружи?", "Ingress"),
    ("Где лежат настройки?", "ConfigMap"),
    ("Куда положить конфигурацию?", "ConfigMap"),
    ("Что является самой маленькой единицей запуска?", "Pod"),
    ("абракадабра", None),
    ("Как приготовить плов?", None),
    ("Какая сегодня погода?", None),
]


def embed(model, texts):
    vectors = np.array(list(model.embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("docs-search")

chunks = [c["text"] for c in load_chunks()]
answerable = sum(1 for _, expected in QUESTIONS if expected)
unrelated = len(QUESTIONS) - answerable

for model_name in MODELS:
    model = TextEmbedding(model_name)
    scores = embed(model, [q for q, _ in QUESTIONS]) @ embed(model, chunks).T

    for threshold in THRESHOLDS:
        hit1 = hit3 = rejected = 0
        for (question, expected), row in zip(QUESTIONS, scores):
            found = [chunks[i] for i in row.argsort()[::-1][:3] if row[i] >= threshold]
            if expected is None:
                rejected += not found
            else:
                hit1 += bool(found) and found[0].startswith(expected)
                hit3 += any(t.startswith(expected) for t in found)

        with mlflow.start_run(run_name=f"{model_name.split('/')[-1]}-{threshold}"):
            mlflow.log_params({"model": model_name, "min_score": threshold})
            mlflow.log_metrics({
                "hit_at_1": hit1 / answerable,
                "hit_at_3": hit3 / answerable,
                "reject_rate": rejected / unrelated,
            })