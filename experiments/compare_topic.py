from pathlib import Path

import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from app.search import embed

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("topic-classifier-cv")

df = pd.read_csv(Path(__file__).parent / "topics.csv")
questions = df["question"].tolist()
y = df["topic"]

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

candidates = {
    "dummy": (DummyClassifier(strategy="most_frequent"), questions),
    "embeddings": (LogisticRegression(C=10, max_iter=1000), embed(questions)),
    "tfidf-chars": (
        make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
            LogisticRegression(C=10, max_iter=1000),
        ),
        questions,
    ),
}

print(f"{'модель':<12} {'среднее':>8} {'разброс':>8}")
for name, (model, X) in candidates.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"{name:<12} {scores.mean():>8.2f} {scores.std():>8.2f}")

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_metrics({"cv_mean": scores.mean(), "cv_std": scores.std()})