# Docs Assistant

A small learning project: a FastAPI service that finds relevant paragraphs in Markdown documents and builds a prompt for an AI chat. It is a simplified RAG pipeline used to practice Docker, CI, Kubernetes and monitoring.

## How it works

```
question -> semantic search in data/*.md -> prompt with sources -> paste into an AI web chat
```

The service does not call an LLM API. You copy the generated prompt into any AI chat yourself.

## Tech stack

- Python 3.12, FastAPI, Uvicorn
- fastembed (`paraphrase-multilingual-MiniLM-L12-v2`), NumPy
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
| `GET /metrics` | Prometheus metrics |

Interactive docs: `http://localhost:8000/docs`

The sample documents and prompt are in Russian.

## Project structure

```
app/                  FastAPI app, search and prompt builder
data/                 Markdown documents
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

## Run with Docker

The embedding model is downloaded during the image build.

```bash
docker build -t docs-assistant:v3 .
docker run --rm -p 8000:8000 docs-assistant:v3
```

## Run on Kubernetes

Requires Docker, kind and kubectl.

```bash
kind create cluster --name study
docker build -t docs-assistant:v3 .
kind load docker-image docs-assistant:v3 --name study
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

## Search quality

`tests/test_search_quality.py` checks that the expected paragraph is in the top 3 results and that unrelated questions return nothing. The similarity threshold is `MIN_SCORE = 0.2` in `app/search.py`.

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

## CI

On every push and pull request, GitHub Actions runs the tests and builds the Docker image.

## Limitations

- The small embedding model can rank the wrong paragraph first, especially for short questions.
- The threshold was chosen on a very small test set.
- Document embeddings are recalculated on every request.
- Grafana and Prometheus data is not persisted.

## Next steps

- Cache document embeddings
- Model versioning with MLflow