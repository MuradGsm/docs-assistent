# Docs Assistant

A small learning project that covers a full MLOps cycle on a toy problem. A FastAPI service finds relevant paragraphs in Markdown documents (semantic search), builds a prompt for an AI chat and classifies the topic of a question with a small ML model. The model is trained, tracked and versioned in MLflow, packaged into a Docker image, deployed to Kubernetes and monitored with Prometheus and Grafana.

## How it works

```
question -> semantic search in data/*.md -> prompt with sources -> paste into an AI web chat
question -> embeddings -> topic classifier (model from MLflow) -> topic, confidence, model version
```

The service does not call an LLM API. You copy the generated prompt into any AI chat yourself.

## Tech stack

- Python 3.12, FastAPI, Uvicorn
- fastembed (`paraphrase-multilingual-MiniLM-L12-v2`), NumPy
- scikit-learn, MLflow, joblib
- pytest, GitHub Actions
- Docker
- Kubernetes (kind)
- Prometheus, Grafana

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `GET /search?q=...` | Matching paragraphs with source file and score |
| `GET /ask?q=...` | Ready-to-use prompt (plain text) |
| `GET /topic?q=...` | Topic of the question, model confidence and model version |
| `GET /metrics` | Prometheus metrics (HTTP and model metrics) |

Interactive docs: `http://localhost:8000/docs`

The sample documents, questions and prompt are in Russian.

## Project structure

```
app/                  FastAPI app, search, prompt builder, topic classifier
data/                 Markdown documents
experiments/          Training data and MLflow scripts
models/               Exported model (committed, copied into the image)
tests/                API and search quality tests
k8s/app.yaml          Application Deployment and Service
k8s/monitoring.yaml   Prometheus and Grafana
.github/workflows/    CI pipeline
Dockerfile
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Run tests

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

`tests/test_search_quality.py` checks that the expected paragraph is in the top 3 search results and that unrelated questions return nothing. The similarity threshold is `MIN_SCORE = 0.2` in `app/search.py`.

## Model lifecycle (MLflow)

The topic classifier predicts one of three topics (`запуск`, `сеть`, `настройки`) from the embedding of a question. Training data: `experiments/topics.csv` (60 labeled questions).

```bash
pip install mlflow scikit-learn pandas
python -m experiments.compare_topic     # cross-validated comparison of dummy, embeddings and TF-IDF baselines
python -m experiments.train_topic       # trains the model and registers a new version in MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Every `train_topic` run creates a new version of `topic-classifier` in the model registry. The version used in production carries the alias `champion`:

```bash
python -c "import mlflow; from mlflow import MlflowClient; mlflow.set_tracking_uri('sqlite:///mlflow.db'); MlflowClient().set_registered_model_alias('topic-classifier', 'champion', 5)"
```

Export the champion model into `models/` before building the image:

```bash
python -m experiments.export_model
```

The model version is part of the image version: rolling back the image rolls back the model. The `scikit-learn` version in `requirements.txt` must match the one used for training.

## Run with Docker

The embedding model is downloaded and the classifier is copied during the image build.

```bash
docker build -t docs-assistant:v5 .
docker run --rm -p 8000:8000 docs-assistant:v5
```

## Run on Kubernetes

Requires Docker, kind and kubectl.

```bash
kind create cluster --name study
docker build -t docs-assistant:v5 .
kind load docker-image docs-assistant:v5 --name study
kubectl apply -f k8s/app.yaml
kubectl apply -f k8s/monitoring.yaml
kubectl get pods
```

When all pods are running, start each command in a separate terminal:

```bash
kubectl port-forward service/docs-assistant 8000:80
kubectl port-forward service/prometheus 9090:9090
kubectl port-forward service/grafana 3000:3000
```

## Monitoring

Open Grafana at `http://localhost:3000` (default login `admin` / `admin`, for local use only). Add a Prometheus data source with the URL `http://prometheus:9090`.

Requests per second:

```
sum by (handler) (rate(http_requests_total[1m]))
```

Average response time in seconds:

```
sum by (handler) (rate(http_request_duration_seconds_sum[5m])) / sum by (handler) (rate(http_request_duration_seconds_count[5m]))
```

Model metrics: predictions per topic and average confidence since start.

```
sum by (topic) (topic_predictions_total)
sum(topic_confidence_sum) / sum(topic_confidence_count)
```

## CI

On every push and pull request, GitHub Actions runs the tests and builds the Docker image.

## Limitations

- The classifier is trained on 60 questions. Cross-validated accuracy is about 0.77 (spread 0.13), and a TF-IDF baseline is statistically indistinguishable (about 0.73).
- Confidence values are low (the current model was trained with strong regularization), so they show relative certainty only.
- Some questions in the dataset are near duplicates, which makes cross-validation slightly optimistic.
- The small embedding model can rank the wrong paragraph first in search, especially for short questions.
- Document embeddings are recalculated on every search request.
- The model file is stored in git and baked into the image. A real setup would use a shared MLflow server and artifact storage.
- Grafana and Prometheus data is not persisted.

## Next steps

- Reject predictions below a confidence threshold
- Prometheus alerts on falling confidence
- Cache document embeddings
- Deployment with Helm