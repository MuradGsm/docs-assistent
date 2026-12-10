from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_topic_returns_known_topic():
    response = client.get("/topic", params={"q": "Где хранить пароли?"})
    data = response.json()
    assert data["topic"] in {"запуск", "сеть", "настройки"}
    assert 0 <= data["confidence"] <= 1
    assert isinstance(data["model_version"], int)


def test_topic_metrics_are_exposed():
    client.get("/topic", params={"q": "Где хранить пароли?"})
    metrics = client.get("/metrics").text
    assert "topic_predictions_total" in metrics
    assert "topic_confidence_bucket" in metrics