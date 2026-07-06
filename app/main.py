from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from llama_cpp import Llama

from app.schemas.generate import GenerateRequest, GenerateResponse
from app.schemas.predict import PredictRequest, PredictResponse

# --- Табличный классификатор из прошлого проекта ---
WINE_MODEL_PATH = Path("models/wine_model.pkl")
CLASS_NAMES = ["class_0", "class_1", "class_2"]
FEATURE_ORDER = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols",
    "proanthocyanins", "color_intensity", "hue",
    "od280/od315_of_diluted_wines", "proline",
]

# --- Языковая модель ---
GGUF_PATH = Path(os.getenv("GGUF_PATH", "models/model-q4.gguf"))
N_THREADS = int(os.getenv("LLM_THREADS", "4"))
SYSTEM_PROMPT = (
    "Ты — ассистент первой линии поддержки телеком-оператора. "
    "Отвечай коротко, вежливо и по делу, на русском языке."
)

# Модель ~400 МБ: грузим ОДИН раз лениво (при первом обращении) и переиспользуем
# в REST и в чате. Ленивая загрузка позволяет поднять приложение без файла модели
# (чат-страница и /predict работают, /generate вернёт 503), а сам GGUF доезжает на
# прод отдельным томом. Двойной загрузки 400 МБ нет — объект один на процесс.
_llm: Llama | None = None


def _get_llm() -> Llama:
    global _llm
    if _llm is None:
        if not GGUF_PATH.exists():
            raise RuntimeError(f"GGUF model not found at {GGUF_PATH}")
        _llm = Llama(
            model_path=str(GGUF_PATH),
            n_ctx=2048,
            n_threads=N_THREADS,
            chat_format="chatml",
            verbose=False,
        )
    return _llm


def _generate(message: str, temperature: float = 0.3,
              top_p: float = 0.9, max_tokens: int = 256) -> str:
    result = _get_llm().create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        repeat_penalty=1.1,
    )
    return result["choices"][0]["message"]["content"].strip()


def _build_chat_demo() -> gr.Blocks:
    def respond(message, history):
        return _generate(message)

    with gr.Blocks(title="Support assistant") as demo:
        gr.Markdown(
            "# 🤖 Ассистент поддержки\n"
            "Дообученная Qwen2.5-0.5B под ответы первой линии поддержки. "
            "Инференс на CPU через llama.cpp — ответ приходит за несколько секунд."
        )
        gr.ChatInterface(fn=respond, type="messages")
    return demo


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.wine_model = joblib.load(WINE_MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    model = request.app.state.wine_model
    row = pd.DataFrame([req.model_dump(by_alias=True)])[FEATURE_ORDER]
    proba = model.predict_proba(row)[0]
    pred_idx = int(proba.argmax())
    return PredictResponse(
        predicted_class=CLASS_NAMES[pred_idx],
        probabilities={CLASS_NAMES[i]: float(round(p, 4)) for i, p in enumerate(proba)},
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    try:
        text = _generate(
            req.message,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
        )
    except RuntimeError as exc:  # модель ещё не доставлена на инстанс
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return GenerateResponse(reply=text)


chat_demo = _build_chat_demo()
app = gr.mount_gradio_app(app, chat_demo, path="/")
