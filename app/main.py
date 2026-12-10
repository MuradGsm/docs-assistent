from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.search import search
from app.prompt import build_prompt
from app.topic import predict_topic

app = FastAPI(title="Docs Assistant")

Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search_docs(q: str):
    return {"results": search(q)}

@app.get("/ask", response_class=PlainTextResponse)
def ask(q: str):
    chunks = search(q)
    if not chunks:
        return "В документах ничего не найдено. Переформулируйте вопрос."
    return build_prompt(q, chunks)

@app.get("/topic")
def topic(q: str):
    return predict_topic(q)