import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import sklearn
from mlflow import MlflowClient

MODEL_NAME = "topic-classifier"
ALIAS = "champion"

OUT_DIR = Path(__file__).resolve().parent.parent / "models"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version

model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")

OUT_DIR.mkdir(exist_ok=True)
joblib.dump(model, OUT_DIR / "topic_classifier.joblib")

info = {"version": int(version), "sklearn": sklearn.__version__}
(OUT_DIR / "topic_classifier.json").write_text(json.dumps(info), encoding="utf-8")

print(f"Выгружена версия {version} (scikit-learn {sklearn.__version__}) в {OUT_DIR}")