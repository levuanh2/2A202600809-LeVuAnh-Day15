from __future__ import annotations
import json
from pathlib import Path
import urllib.request
import re
from src.reflexion_lab.schemas import QAExample
from src.reflexion_lab.utils import load_dataset, normalize_answer
from src.reflexion_lab import prompts

OLLAMA_URL = "http://localhost:11434/api/chat"

def _call_ollama(system: str, user: str, model: str = "gemma2:2b", temperature: float = 0.2) -> str:
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (body.get("message") or {}).get("content", "").strip()

def _parse_score_from_text(text: str):
    m = re.search(r"\b([01])\b", text)
    if m:
        return int(m.group(1))
    lowered = text.lower()
    if "correct" in lowered and "incorrect" not in lowered and "wrong" not in lowered:
        return 1
    if "incorrect" in lowered or "wrong" in lowered or "not correct" in lowered:
        return 0
    return None

examples = load_dataset("data/test_set.json")[:1]
example = examples[0]
answer = "Terry Richardson"

user_prompt = (
    f"Question: {example.question}\n"
    f"Gold answer: {example.gold_answer}\n"
    f"Predicted answer: {answer}\n\n"
    "Judge whether the predicted answer is correct (1) or incorrect (0). "
    "Also give a short reason and list any missing evidence or spurious claims."
)
text = _call_ollama(prompts.EVALUATOR_SYSTEM, user_prompt, temperature=0.0)
print("RAW EVALUATOR OUTPUT:")
print(text)
print("\n---")
print("score_from_regex:", _parse_score_from_text(text))
print("score_from_normalize:", 1 if normalize_answer(answer) == normalize_answer(example.gold_answer) else 0)
