import os
from pathlib import Path

import pytest

# Happy-path генерации требует реального GGUF рядом. В CI файла модели нет
# (он доезжает на прод отдельным томом), поэтому тест сам пропускается —
# тракт «HTTP → llama.cpp» проверяем локально и на проде.
_MODEL = Path(os.getenv("GGUF_PATH", "models/model-q4.gguf"))
needs_model = pytest.mark.skipif(not _MODEL.exists(), reason="GGUF model file not present")


@needs_model
def test_generate_happy_path(client):
    response = client.post("/generate", json={"message": "Как проверить остаток минут?", "max_tokens": 16})
    assert response.status_code == 200

    body = response.json()
    assert isinstance(body["reply"], str)
    assert len(body["reply"]) > 0


def test_generate_empty_message_returns_422(client):
    response = client.post("/generate", json={"message": ""})
    assert response.status_code == 422


def test_chat_root_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "gradio" in response.text.lower()
