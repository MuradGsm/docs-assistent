from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.json() == {"status": "ok"}


def test_search_finds_deployment():
    response = client.get("/search", params={"q": "Что управляет подами?"})
    results = response.json()['results']
    assert results
    assert "Deployment" in results[0]["text"]


def task_ask_without_matches():
    response = client.get('/ask', params ={"q": "абракадабра"})
    assert "ничего не найдено" in response.text