"""Честное сравнение базовой и дообученной модели на отложенной выборке val.jsonl.

Считает ROUGE-L обеих моделей относительно эталонных ответов, раскладывает пары
ответов бок о бок и рисует две картинки для материалов недели:
  images/02_colab_training.png    — кривая обучающего лосса
  images/03_base_vs_finetuned.png — ответы база vs дообученная бок о бок

Запуск: conda run --no-capture-output -n mentoring python finetune/evaluate.py
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMG = REPO / "images"
IMG.mkdir(exist_ok=True)
BASE_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MERGED = HERE / "merged"
N_EVAL = 30

SYSTEM_PROMPT = (
    "Ты — ассистент первой линии поддержки телеком-оператора. "
    "Отвечай коротко, вежливо и по делу, на русском языке."
)
device = "mps" if torch.backends.mps.is_available() else "cpu"


class RuTokenizer:
    """rouge_score по умолчанию режет всё не-ASCII ([^a-z0-9]) и убивает кириллицу.

    Этот токенайзер сохраняет слова на любом языке (\\w+ с Unicode), поэтому
    ROUGE-L считается по русским словам, а не по обрывкам латиницы/цифр.
    """

    def tokenize(self, text: str):
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def perplexity(model, tokenizer, ex) -> float:
    """Перплексия модели на полном чат-примере — санитарный сигнал качества."""
    text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
    ids = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**ids, labels=ids["input_ids"])
    return float(torch.exp(out.loss).item())


def answer(model, tokenizer, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device).eval()
    return mdl, tok


def main() -> None:
    val = [json.loads(l) for l in (REPO / "data/val.jsonl").read_text().splitlines() if l.strip()]
    val = val[:N_EVAL]
    print(f"eval on {len(val)} held-out examples")

    base, base_tok = load(BASE_NAME)
    ft, ft_tok = load(str(MERGED))

    scorer = rouge_scorer.RougeScorer(["rougeL"], tokenizer=RuTokenizer())
    rows, base_r, ft_r, base_p, ft_p = [], [], [], [], []
    for i, ex in enumerate(val):
        user = next(m["content"] for m in ex["messages"] if m["role"] == "user")
        ref = next(m["content"] for m in ex["messages"] if m["role"] == "assistant")
        b = answer(base, base_tok, user)
        f = answer(ft, ft_tok, user)
        base_r.append(scorer.score(ref, b)["rougeL"].fmeasure)
        ft_r.append(scorer.score(ref, f)["rougeL"].fmeasure)
        base_p.append(perplexity(base, base_tok, ex))
        ft_p.append(perplexity(ft, ft_tok, ex))
        rows.append({"user": user, "ref": ref, "base": b, "ft": f})
        print(f"[{i + 1}/{len(val)}] rougeL base={base_r[-1]:.3f} ft={ft_r[-1]:.3f}")

    base_avg = sum(base_r) / len(base_r)
    ft_avg = sum(ft_r) / len(ft_r)
    base_ppl = sum(base_p) / len(base_p)
    ft_ppl = sum(ft_p) / len(ft_p)
    print(f"\nROUGE-L base={base_avg:.3f}  finetuned={ft_avg:.3f}")
    print(f"Perplexity base={base_ppl:.2f}  finetuned={ft_ppl:.2f}")

    # таблица + пары ответов в md
    report = [
        "# Оценка: база vs дообученная\n",
        f"Отложенная выборка val.jsonl, {len(val)} примеров, greedy-декодирование.\n",
        "| Модель | ROUGE-L на val | Перплексия на val |",
        "|---|---|---|",
        f"| Базовая Qwen2.5-0.5B | {base_avg:.3f} | {base_ppl:.2f} |",
        f"| Дообученная | {ft_avg:.3f} | {ft_ppl:.2f} |\n",
        "## Пары ответов бок о бок\n",
    ]
    for ex in rows[:6]:
        report += [
            f"**Вопрос:** {ex['user']}",
            f"- *Эталон:* {ex['ref']}",
            f"- *База:* {ex['base']}",
            f"- *Дообученная:* {ex['ft']}\n",
        ]
    (HERE / "eval_report.md").write_text("\n".join(report), encoding="utf-8")
    (HERE / "eval_scores.json").write_text(json.dumps(
        {"base_rougeL": base_avg, "ft_rougeL": ft_avg,
         "base_perplexity": base_ppl, "ft_perplexity": ft_ppl, "n": len(val)},
        ensure_ascii=False, indent=2))

    _plot_loss()
    _plot_side_by_side(rows, base_avg, ft_avg)
    print("images written to", IMG)


def _plot_loss() -> None:
    hist_path = HERE / "loss_history.json"
    if not hist_path.exists():
        return
    hist = json.loads(hist_path.read_text())
    if not hist:
        return
    steps = [h["step"] for h in hist]
    loss = [h["loss"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, loss, color="#0d6efd", linewidth=2)
    ax.scatter(steps, loss, color="#0d6efd", s=12)
    ax.set_xlabel("шаг обучения")
    ax.set_ylabel("training loss")
    ax.set_title("QLoRA-дообучение: обучающий лосс")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "02_colab_training.png", dpi=130)
    plt.close(fig)


def _plot_side_by_side(rows, base_avg, ft_avg) -> None:
    picks = rows[:3]
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.4 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    for ax, ex in zip(axes, picks):
        ax.axis("off")
        q = textwrap.fill(ex["user"], 90)
        b = textwrap.fill(ex["base"], 60)
        f = textwrap.fill(ex["ft"], 60)
        ax.text(0.0, 1.0, "Вопрос: " + q, va="top", ha="left", fontsize=10, weight="bold",
                transform=ax.transAxes)
        ax.text(0.0, 0.62, "Базовая:\n" + b, va="top", ha="left", fontsize=9,
                transform=ax.transAxes, color="#8a5a00",
                bbox=dict(boxstyle="round", fc="#fff3cd", ec="#ffc107", alpha=0.6))
        ax.text(0.52, 0.62, "Дообученная:\n" + f, va="top", ha="left", fontsize=9,
                transform=ax.transAxes, color="#0f5132",
                bbox=dict(boxstyle="round", fc="#d4edda", ec="#28a745", alpha=0.6))
    fig.suptitle(f"База (ROUGE-L {base_avg:.2f}) vs Дообученная (ROUGE-L {ft_avg:.2f})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(IMG / "03_base_vs_finetuned.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
