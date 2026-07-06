FROM python:3.11-slim

WORKDIR /app

# компилятор нужен, если llama-cpp-python собирается из исходников
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
# обе модели кладём в образ: табличную из репо, GGUF — скачанный из S3 на шаге сборки
COPY models/wine_model.pkl ./models/wine_model.pkl
COPY models/model-q4.gguf ./models/model-q4.gguf

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
