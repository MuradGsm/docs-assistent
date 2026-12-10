from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_topic_returns_known_topic():
    response = client.get("/topic", params={"q": "Где хранить пароли?"})
    data = response.json()
    assert data["topic"] in {"запуск", "сеть", "настройки"}
    assert 0 <= data["confidence"] <= 1
    assert isinstance(data["model_version"], int)