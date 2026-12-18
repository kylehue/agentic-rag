"""Evaluation metrics: retrieval, answer, citation, and agent-ops."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# --- retrieval ---


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Fraction of gold ids found in the top-k retrieved ids."""
    if not gold:
        return 1.0
    top = retrieved[:k]
    return len(set(top) & gold) / len(gold)


def mrr(retrieved: list[str], gold: set[str]) -> float:
    """Reciprocal rank of the first retrieved item that is in gold (else 0)."""
    for rank, item in enumerate(retrieved, start=1):
        if item in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@k: a retrieved id is relevant iff it is in gold."""
    if not gold:
        return 1.0
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in gold:
            dcg += 1.0 / math.log2(rank + 1)
    # Ideal: as many relevant as min(len(gold), k) occupy the top slots.
    ideal_n = min(len(gold), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


# --- answer: SQuAD span metrics ---

# The agent's citation markers (#[1], #[2], ...). They are not part of the
# answer, and their digits would otherwise count as numbers in the answer.
_CITATION_RE = re.compile(r"#\[\d+\]")


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub(" ", text)


def _normalize(text: str) -> str:
    text = strip_citations(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def em(prediction: str, gold_answers: list[str]) -> float:
    """Exact match: 1.0 if the normalized prediction equals any gold answer."""
    p = _normalize(prediction)
    return 1.0 if p in {_normalize(g) for g in gold_answers} else 0.0


def f1(prediction: str, gold_answers: list[str]) -> float:
    """SQuAD F1 against the best-matching gold answer (token overlap)."""
    p = _normalize(prediction)
    best = 0.0
    for gold in gold_answers:
        g = _normalize(gold)
        if not g:
            continue
        common = Counter(p.split()) & Counter(g.split())
        n_common = sum(common.values())
        if n_common == 0:
            continue
        p_prec = n_common / len(p.split())
        p_rec = n_common / len(g.split())
        best = max(best, 2 * p_prec * p_rec / (p_prec + p_rec))
    return best


# --- answer: table / numeric metrics ---

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[str]:
    out = set()
    for match in _NUM_RE.finditer(text):
        value = match.group(0).replace(",", "")
        try:
            out.add(str(float(value)))
        except ValueError:
            out.add(value)
    return out


def _strings(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z'&\-\.]*", text)
    return {w.lower() for w in words}


def table_match(prediction: str, gold_answers: list[str]) -> float:
    """1.0 if every gold value is present in the prediction.

    Gold values that parse as numbers are matched numerically (so 15, 15.0 and
    1,500 agree); everything else is matched as a normalized substring/word.
    """
    if not gold_answers:
        return 1.0
    prediction = strip_citations(prediction)
    pred_nums = _numbers(prediction)
    pred_low = prediction.lower()
    for value in gold_answers:
        stripped = str(value).strip()
        if not stripped:
            # A NULL cell in the gold result: there's no text to look for, and
            # its row is still checked through the row's other values.
            continue
        try:
            if str(float(stripped.replace(",", ""))) in pred_nums:
                continue
        except ValueError:
            pass
        if stripped and stripped.lower() in pred_low:
            continue
        if _strings(stripped) and _strings(stripped) <= _strings(prediction):
            continue
        return 0.0
    return 1.0


# --- citation ---


@dataclass
class CitationScores:
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    cited_count: int = 0
    gold_count: int = 0
    grounded: bool = False  # at least one citation resolves to a real chunk


def citation_metrics(cited: set[str], gold: set[str]) -> CitationScores:
    """Precision/recall/F1 of cited origin ids against the gold origin ids.

    ``cited`` is the set of origin_source_ids the answer actually cited;
    ``gold`` the origin id(s) the question is about. Grounded is True when the
    answer cites at least one real id.
    """
    cited = {c for c in cited if c}
    gold = {g for g in gold if g}
    hit = len(cited & gold)
    precision = hit / len(cited) if cited else 0.0
    recall = hit / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return CitationScores(
        precision=precision,
        recall=recall,
        f1=f1,
        cited_count=len(cited),
        gold_count=len(gold),
        grounded=bool(cited),
    )


# --- agent ops ---


@dataclass
class OpMetrics:
    tool_rounds: int = 0
    tool_calls: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    sql_queries: list[str] = field(default_factory=list)
    budget_hit: bool = False


def tool_histogram(tool_calls: list[str]) -> Counter:
    return Counter(tool_calls)
