import json
import random
from pathlib import Path

random.seed(42)  # фиксируем разбиение, чтобы у всех вышло одинаково

raw = [json.loads(line) for line in Path("data/support_raw.jsonl").read_text().splitlines() if line.strip()]

# Убираем точные и почти-точные дубликаты по тексту вопроса
seen: set[str] = set()
clean: list[dict] = []
for item in raw:
    user_msg = next(m["content"] for m in item["messages"] if m["role"] == "user")
    key = user_msg.strip().lower()
    if key in seen:
        continue
    seen.add(key)
    clean.append(item)

random.shuffle(clean)
n_val = max(1, len(clean) // 10)  # 10% на валидацию
val, train = clean[:n_val], clean[n_val:]

Path("data/train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train))
Path("data/val.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val))

lengths = [len(m["content"]) for x in clean for m in x["messages"] if m["role"] == "assistant"]
print(f"Всего чистых: {len(clean)}, train: {len(train)}, val: {len(val)}")
print(f"Длина ответа (символов): медиана {sorted(lengths)[len(lengths) // 2]}, макс {max(lengths)}")
