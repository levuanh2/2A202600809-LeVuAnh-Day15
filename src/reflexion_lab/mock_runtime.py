from __future__ import annotations
import json
import re
import time
import urllib.request
import urllib.error
from typing import Optional, Tuple
from .schemas import QAExample, JudgeResult, ReflectionEntry
from .utils import normalize_answer
from . import prompts

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma2:2b"
REQUEST_TIMEOUT = 120

FIRST_ATTEMPT_WRONG = {"hp2": "London", "hp4": "Atlantic Ocean", "hp6": "Red Sea", "hp8": "Andes"}
FAILURE_MODE_BY_QID = {"hp2": "incomplete_multi_hop", "hp4": "wrong_final_answer", "hp6": "entity_drift", "hp8": "entity_drift"}


def _call_ollama(system: str, user: str, model: str = DEFAULT_MODEL, temperature: float = 0.2) -> str:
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
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (body.get("message") or {}).get("content", "").strip()


def _strip_code_fence(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s*```$", "", text, flags=re.IGNORECASE).strip()


def _parse_evaluator_json(text: str) -> Optional[dict]:
    cleaned = _strip_code_fence(text)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def _parse_score_from_text(text: str) -> Optional[int]:
    obj = _parse_evaluator_json(text)
    if obj is not None and isinstance(obj.get("score"), int):
        return int(obj["score"])
    m = re.search(r"\b([01])\b", text)
    if m:
        return int(m.group(1))
    lowered = text.lower()
    if "correct" in lowered and "incorrect" not in lowered and "wrong" not in lowered:
        return 1
    if "incorrect" in lowered or "wrong" in lowered or "not correct" in lowered:
        return 0
    return None


def _extract_final_answer(text: str) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for line in reversed(lines):
        if re.search(r"^(answer|đáp án|final answer)\s*[:\-]\s*.+", line, re.IGNORECASE):
            return re.sub(r"^(answer|đáp án|final answer)\s*[:\-]\s*", "", line, flags=re.IGNORECASE).strip()
    return lines[-1]


def _parse_reflection_text(text: str) -> Tuple[str, str]:
    lesson = ""
    strategy = ""
    lower = text.lower()
    lesson_match = re.search(r"(lesson|bài học|takeaway)[^\n]*\n(.+?)(\n\n|\Z)", lower, re.DOTALL)
    strategy_match = re.search(r"(strategy|chiến thuật|plan)[^\n]*\n(.+?)(\n\n|\Z)", lower, re.DOTALL)
    if lesson_match:
        lesson = lesson_match.group(2).strip()
    if strategy_match:
        strategy = strategy_match.group(2).strip()
    if not lesson:
        lesson = text.split("\n")[0].strip()
    if not strategy:
        strategy = text.strip()
    return lesson, strategy


def actor_answer(example: QAExample, attempt_id: int, agent_type: str, reflection_memory: list[str]) -> Tuple[str, int, int]:
    ctx_parts = []
    for chunk in example.context:
        ctx_parts.append(f"Title: {chunk.title}\nText: {chunk.text}\n")
    context_text = "\n".join(ctx_parts)
    memory_text = "\n".join(f"- {m}" for m in reflection_memory) if reflection_memory else "(none)"
    user_prompt = (
        f"Question: {example.question}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Reflection memory from previous attempts:\n{memory_text}\n\n"
        "Answer the question using the context. Provide only the final answer. "
        "If the answer is a short phrase, put it on its own line."
    )
    start = time.perf_counter()
    text = _call_ollama(prompts.ACTOR_SYSTEM, user_prompt)
    latency_ms = int((time.perf_counter() - start) * 1000)
    answer = _extract_final_answer(text)
    token_estimate = len((user_prompt + " " + text).split())
    return answer, latency_ms, token_estimate


def evaluator(example: QAExample, answer: str) -> JudgeResult:
    user_prompt = (
        f"Question: {example.question}\n"
        f"Gold answer: {example.gold_answer}\n"
        f"Predicted answer: {answer}\n\n"
        "Judge whether the predicted answer is correct (1) or incorrect (0). "
        "Also give a short reason and list any missing evidence or spurious claims."
    )
    start = time.perf_counter()
    text = _call_ollama(prompts.EVALUATOR_SYSTEM, user_prompt, temperature=0.0)
    latency_ms = int((time.perf_counter() - start) * 1000)
    score = _parse_score_from_text(text)
    if score is None:
        score = 1 if normalize_answer(answer) == normalize_answer(example.gold_answer) else 0
    obj = _parse_evaluator_json(text)
    if obj is not None:
        reason = str(obj.get("reason", "")).strip()
        missing = obj.get("missing_evidence")
        spurious = obj.get("spurious_claims")
    else:
        cleaned = _strip_code_fence(text)
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        reason = lines[0] if lines else (text.split("\n")[0].strip() if text else "No evaluator output.")
        missing = []
        spurious = []
    return JudgeResult(score=score, reason=reason, missing_evidence=missing, spurious_claims=spurious, latency_ms=latency_ms, token_estimate=len((user_prompt + " " + text).split()))


def reflector(example: QAExample, attempt_id: int, judge: JudgeResult) -> ReflectionEntry:
    user_prompt = (
        f"Question: {example.question}\n"
        f"Wrong answer: {example.gold_answer}\n"
        f"Judge reason: {judge.reason}\n\n"
        "Analyze why the answer was wrong and propose a strategy for the next attempt."
    )
    start = time.perf_counter()
    text = _call_ollama(prompts.REFLECTOR_SYSTEM, user_prompt, temperature=0.3)
    latency_ms = int((time.perf_counter() - start) * 1000)
    lesson, next_strategy = _parse_reflection_text(text)
    return ReflectionEntry(
        attempt_id=attempt_id,
        failure_reason=judge.reason,
        lesson=lesson,
        next_strategy=next_strategy,
        latency_ms=latency_ms,
        token_estimate=len((user_prompt + " " + text).split()),
    )
