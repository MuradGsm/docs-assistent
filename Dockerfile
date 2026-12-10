FROM python:3.12-slim

WORKDIR /code
ENV FASTEMBED_CACHE_PATH=/code/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY models ./models
COPY data ./data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]