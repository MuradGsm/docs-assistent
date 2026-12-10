from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from app.search import embed

TEST_SIZE = 0.3   
MAX_ITER = 1000 
C = 1
SEED = 42  

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("topic-classifier")

df = pd.read_csv(Path(__file__).parent / "topics.csv")

questions = df["question"].tolist()
X = embed(questions)
y = df["topic"]

X_train, X_test, y_train, y_test, q_train, q_test = train_test_split(
    X, y, questions, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

model = LogisticRegression(C=C, max_iter=MAX_ITER)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

with mlflow.start_run(run_name="logreg-embeddings"):
    mlflow.log_params({"test_size": TEST_SIZE, "max_iter": MAX_ITER, "seed": SEED, "C": C})
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, name="model", registered_model_name="topic-classifier")

print(f"Обучающих вопросов: {len(q_train)}, проверочных: {len(q_test)}")
print(f"accuracy: {accuracy:.2f}")

errors = [
    (q, true, pred)
    for q, true, pred in zip(q_test, y_test, predictions)
    if true != pred
]
if errors:
    print("\nОшибки модели:")
    for q, true, pred in errors:
        print(f"- {q}\n  правильно: {true}, модель ответила: {pred}")
else:
    print("Ошибок нет")