def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    return (
        "Ответь на вопрос только по тексту ниже и укажи файл-источник. "
        "Если ответа в тексте нет, так и скажи.\n\n"
        f"Текст:\n{context}\n\n"
        f"Вопрос: {question}"
    )