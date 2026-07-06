# nlp-task-api: дообученный LLM-ассистент поддержки

Сервис на FastAPI, который обслуживает дообученную языковую модель через чат и REST. Модель `Qwen2.5-0.5B-Instruct` дообучена методом LoRA/QLoRA под ответы первой линии поддержки телеком-оператора, квантована в GGUF (Q4_K_M) и запускается на CPU через llama.cpp.

- **Живое демо (чат):** https://185-46-10-166.nip.io/
- **REST-эндпоинт:** POST https://185-46-10-166.nip.io/generate
- **Swagger UI:** https://185-46-10-166.nip.io/docs

## Что внутри

- `notebooks/finetune_qlora.ipynb` — дообучение QLoRA на T4 в Colab: 4-битная база, LoRA-адаптер, SFT, слияние адаптера
- `app/main.py` — FastAPI: чат на `/`, `/generate` (LLM) и `/predict` (табличный классификатор вина), модель грузится один раз (лениво) и переиспользуется
- `models/model-q4.gguf` — квантованная модель; в git не хранится, лежит в приватном S3-бакете (reg.ru Cloud). Deploy-workflow скачивает её из S3 (ключи в GitHub secrets) и запекает в образ
- `data/prepare.py` — очистка и train/val-разбиение датасета поддержки
- `Dockerfile` + `.github/workflows/` — CI (тесты) и автодеплой на VPS через GHCR + SSH; модель — из S3

## Архитектура

```mermaid
flowchart LR
    Browser[Человек в браузере] -->|GET /| Chat[Gradio chat]
    Client[Программный клиент] -->|POST /generate| REST[FastAPI REST]
    Chat -->|create_chat_completion| LLM
    REST -->|create_chat_completion| LLM
    LLM[llama.cpp<br/>model-q4.gguf]
```

## Как запустить локально

```bash
conda create -n task-api python=3.11 -y
conda activate task-api
pip install -r requirements.txt

python scripts/train_wine.py          # табличная модель-заглушка
# скачайте GGUF из S3 (нужны ключи), либо соберите по гайду недели:
# aws s3 cp s3://models-example/nlp-task-api/model-q4.gguf models/ \
#   --endpoint-url https://s3.regru.cloud
uvicorn app.main:app
```

Откройте http://127.0.0.1:8000/ для чата, /docs для Swagger.

## Оговорка про латентность

Инференс идёт на CPU через llama.cpp, поэтому ответ приходит за секунды, а не миллисекунды. Замер на проде (VPS с 2 ядрами, ответ ~80 токенов): **~1.8–2.8 с** на запрос. Это осознанный выбор под дешёвый хостинг без GPU. Под нагрузкой в проде модель обслуживал бы GPU-движок (vLLM / TGI) с KV-cache и continuous batching.

## Качество дообучения

На отложенной выборке (`val.jsonl`, 30 примеров, greedy): ROUGE-L вырос с **0.105** (базовая) до **0.155** (дообученная), перплексия упала с **19.5** до **3.0** — дообучение сдвинуло ответы в тон поддержки и научило модель целевым формулировкам. Модель на 0.5B маленькая, поэтому изредка проскакивает несвязный токен — это ожидаемо для такого размера.

## Стек

Python 3.11 · LoRA/QLoRA (PEFT + TRL) · GGUF / llama.cpp · llama-cpp-python · FastAPI · Pydantic v2 · Gradio · S3 (reg.ru Cloud) · Docker · GitHub Actions · GHCR · nginx · Let's Encrypt
