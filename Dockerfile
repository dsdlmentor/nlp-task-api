FROM python:3.11-slim

WORKDIR /app

# компилятор нужен, если llama-cpp-python собирается из исходников
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
# табличная модель маленькая — кладём в образ; GGUF монтируется томом на проде
COPY models/wine_model.pkl ./models/wine_model.pkl

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
