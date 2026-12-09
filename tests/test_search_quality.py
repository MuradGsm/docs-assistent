import pytest

from app.search import search


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Кто перезапускает сломанные контейнеры?", "Deployment"),
        ("Где хранить пароли?", "Secret"),
        ("Как открыть доступ к приложению снаружи?", "Ingress"),
        ("Где лежат настройки?", "ConfigMap"),
        ("Куда положить конфигурацию?", "ConfigMap"),
        ("Где задать параметры приложения?", "ConfigMap"),
    ],
)
def test_expected_chunk_in_top3(question, expected):
    texts = [r["text"] for r in search(question)]
    assert any(t.startswith(expected) for t in texts), texts


@pytest.mark.parametrize(
    "question",
    ["абракадабра", "Как приготовить плов?", "Какая сегодня погода?"],
)
def test_unrelated_question_finds_nothing(question):
    assert search(question) == []