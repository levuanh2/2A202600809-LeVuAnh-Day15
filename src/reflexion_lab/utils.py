from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Iterable
from .schemas import QAExample, RunRecord

def normalize_answer(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def load_dataset(path: str | Path) -> list[QAExample]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("data", [])
    out: list[QAExample] = []
    for item in items:
        qid = item.get("qid") or item.get("_id", "")
        question = item.get("question", "")
        answer = item.get("gold_answer") or item.get("answer", "")
        level = item.get("difficulty") or item.get("level", "medium")
        ctx_raw = item.get("context", [])
        context: list[dict] = []
        if ctx_raw and isinstance(ctx_raw[0], list):
            for title, sentences in ctx_raw:
                text = " ".join(sentences)
                context.append({"title": title, "text": text})
        else:
            for chunk in ctx_raw:
                if isinstance(chunk, dict):
                    context.append({"title": chunk.get("title", ""), "text": chunk.get("text", "")})
        out.append(QAExample(qid=str(qid), difficulty=str(level), question=str(question), gold_answer=str(answer), context=context))
    return out

def save_jsonl(path: str | Path, records: Iterable[RunRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(record.model_dump_json() + "\n")
