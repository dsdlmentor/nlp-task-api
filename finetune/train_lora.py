"""Локальное дообучение Qwen2.5-0.5B-Instruct под ответы поддержки (LoRA, MPS).

Это локальный аналог Colab-ноутбука finetune_qlora.ipynb: там QLoRA (4-битная база
через bitsandbytes на CUDA), здесь — плейн-LoRA в fp32 на Apple Silicon (MPS), т.к.
4-битный bitsandbytes требует CUDA. Для цепочки датасет→модель→GGUF→сервис результат
эквивалентен: получаем слитую модель, дообученную на нашем домене.

Запуск (env mentoring, есть torch+MPS+peft+trl):
    conda run --no-capture-output -n mentoring python finetune/train_lora.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_MERGED = HERE / "merged"

SMOKE = "--smoke" in sys.argv  # быстрый прогон на 20 примерах / 2 шага для проверки API

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device = {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)

train_ds = load_dataset("json", data_files=str(REPO / "data/train.jsonl"), split="train")
if SMOKE:
    train_ds = train_ds.select(range(min(20, len(train_ds))))
print(f"train examples: {len(train_ds)}")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir=str(HERE / "sft_out"),
    num_train_epochs=(1 if SMOKE else 2),
    max_steps=(2 if SMOKE else -1),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=(1 if SMOKE else 5),
    max_length=512,
    packing=False,
    report_to=[],
    fp16=False,
    bf16=False,
    save_strategy="no",
    use_cpu=(device == "cpu"),
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    peft_config=peft_config,
    processing_class=tokenizer,
)

# доля обучаемых параметров — должна быть порядка процента
trainer.model.print_trainable_parameters()

trainer.train()

# кривая обучающего лосса — для графика
history = [{"step": e["step"], "loss": e["loss"]} for e in trainer.state.log_history if "loss" in e]
(HERE / "loss_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2))
print(f"logged {len(history)} loss points")

# слияние адаптера в веса (fp32) и сохранение обычной модели
merged = trainer.model.merge_and_unload()
merged.save_pretrained(OUT_MERGED)
tokenizer.save_pretrained(OUT_MERGED)
print(f"saved merged model -> {OUT_MERGED}")
