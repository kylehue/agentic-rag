"""LLM-as-judge for open-ended answer quality.

The deterministic metrics (exact match, table match, citation recall) cover SQuAD and Spider well, but for abstractive SQuAD questions a judge adds a semantic correctness and faithfulness signal. The judge is optional (it needs an LLM key) and its verdicts are cached per (question, answer) so a re-run does not re-cost a settled question.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from app.llm.base import ChatMessage

JUDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "judge"

_JUDGE_PROMPT = """You are grading a retrieval-augmented answer.

Question: {question}
Expected answer(s): {gold}
System answer: {prediction}

Judge on two axes. Be strict about factual correctness.
- correct: does the system answer contain the expected fact? (ignore wording)
- faithful: is the system answer grounded in the provided context, with no invented facts?

Context:
{context}

Return ONLY a JSON object: {{"correct": 0 or 1, "faithful": 0 or 1, "reason": "<= 20 words"}}"""


@dataclass(frozen=True)
class Verdict:
    correct: int
    faithful: int
    reason: str

    @property
    def correct_score(self) -> float:
        return float(self.correct)


def _cache_key(question: str, prediction: str) -> str:
    raw = f"{question}\x00{prediction}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, Verdict]:
    path = JUDGE_DIR / "cache.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: Verdict(**v) for k, v in data.items()}


def _save_cache(cache: dict[str, Verdict]) -> None:
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    path = JUDGE_DIR / "cache.json"
    path.write_text(
        json.dumps(
            {k: v.__dict__ for k, v in cache.items()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _parse_verdict(text: str) -> Verdict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()
    obj = json.loads(text)
    return Verdict(
        correct=int(obj.get("correct", 0)) % 2,
        faithful=int(obj.get("faithful", 0)) % 2,
        reason=str(obj.get("reason", "")),
    )


async def judge_answer(
    llm,
    *,
    question: str,
    prediction: str,
    gold_answers: list[str],
    context: str,
    use_cache: bool = True,
) -> Verdict:
    """Judge one answer; cached by (question, prediction)."""
    if use_cache:
        cache = _load_cache()
        key = _cache_key(question, prediction)
        if key in cache:
            return cache[key]

    prompt = _JUDGE_PROMPT.format(
        question=question,
        gold="; ".join(str(g) for g in gold_answers),
        prediction=prediction,
        context=context[:6000],
    )
    result = await llm.answer(prompt)
    verdict = _parse_verdict(result)

    if use_cache:
        cache = _load_cache()
        cache[_cache_key(question, prediction)] = verdict
        _save_cache(cache)
    return verdict
