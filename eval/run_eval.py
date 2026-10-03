"""The evaluation runner.

Ingests the dataset corpus, then scores the system on two seams:

- Retrieval: `RagService.retrieve(query, chat_id)` -> grade the returned
  origin_source_ids against the golden ids (recall / MRR / nDCG).
- Agent: `RagAgentService.ask(query, chat_id)` -> grade the answer text, its
  `chunk_refs` (citations), and the run's tool trace (ops).

Crash-safe and resumable: each question's record is appended to a JSONL file
the moment it is scored, so a run that dies (OOM, Ctrl-C, ...) keeps its
progress. Re-running skips questions whose id is already on disk; the LLM judge
is also cached by (question, answer), so a resume is cheap. Aggregates and the
pretty per-dataset JSON are written at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eval.src import metrics
from eval.src.judge import judge_answer
from eval.src.pipeline import SQUAD_CHAT, SPIDER_CHAT, WORK_DIR, Pipeline

RESULTS_DIR = WORK_DIR / "results"
SQUAD_RESULTS = RESULTS_DIR / "squad.jsonl"
SPIDER_RESULTS = RESULTS_DIR / "spider.jsonl"
SUMMARY = RESULTS_DIR / "summary.json"


# --- per-question result shapes ---


@dataclass
class SquadResult:
    id: str
    question: str
    retrieved_ids: list[str] = field(default_factory=list)
    gold_ids: list[str] = field(default_factory=list)
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    answer: str = ""
    gold_answers: list[str] = field(default_factory=list)
    exact_match: float = 0.0
    f1: float = 0.0
    judge_correct: int = -1
    judge_faithful: int = -1
    cited_ids: list[str] = field(default_factory=list)
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    citation_f1: float = 0.0
    grounded: bool = False
    latency_ms: float = 0.0
    tool_rounds: int = 0
    tool_calls: list[str] = field(default_factory=list)


@dataclass
class SpiderResult:
    id: str
    question: str
    retrieved_ids: list[str] = field(default_factory=list)
    gold_ids: list[str] = field(default_factory=list)
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    answer: str = ""
    gold_answers: list[str] = field(default_factory=list)
    table_match: float = 0.0
    cited_ids: list[str] = field(default_factory=list)
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    citation_f1: float = 0.0
    grounded: bool = False
    latency_ms: float = 0.0
    tool_rounds: int = 0
    sql_queries: list[str] = field(default_factory=list)


# --- JSONL persistence (crash-safe resume) ---


def _load_records(path: Path) -> list[dict]:
    """The records appended so far (tolerant of a truncated last line)."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _done_ids(records: list[dict]) -> set[str]:
    return {str(r["id"]) for r in records if r.get("id")}


def _append_record(path: Path, record: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- helpers ---


def _retrieval_metrics(retrieved: list[str], gold: list[str]) -> dict[str, float]:
    gold_set = set(gold)
    return {
        "recall_at_5": metrics.recall_at_k(retrieved, gold_set, 5),
        "recall_at_10": metrics.recall_at_k(retrieved, gold_set, 10),
        "mrr": metrics.mrr(retrieved, gold_set),
        "ndcg_at_5": metrics.ndcg_at_k(retrieved, gold_set, 5),
    }


def _citations(
    chunk_refs: dict[str, dict[str, str]], gold: list[str]
) -> tuple[list[str], dict[str, float | bool]]:
    origin_ids = {v.get("origin_source_id") for v in chunk_refs.values()}
    cited_ids = sorted(origin_id for origin_id in origin_ids if origin_id)
    scores = metrics.citation_metrics(set(cited_ids), set(gold))
    return cited_ids, {
        "citation_precision": scores.precision,
        "citation_recall": scores.recall,
        "citation_f1": scores.f1,
        "grounded": scores.grounded,
    }


def _agent_ops(history: list[dict]) -> tuple[list[str], int, list[str]]:
    """(tool_calls, tool_rounds, sql_queries) from a chat's streamed history."""
    calls: list[str] = []
    rounds: int = 0
    sqls: list[str] = []
    for item in history:
        if item["type"] == "tool_call":
            calls.append(item["name"])
            if item["name"] in (
                "validate_chunk_as_structured_data",
                "perform_sql_to_document",
            ):
                rounds += 1
            if item["name"] == "perform_sql_to_document":
                sql = (item.get("arguments") or {}).get("sql_query", "")
                if sql:
                    sqls.append(sql)
    return calls, rounds, sqls


# --- SQuAD ---


async def eval_squad(
    pipeline: Pipeline, golden: list[dict], mapping: dict[str, str]
) -> None:
    done = _done_ids(_load_records(SQUAD_RESULTS))
    remaining = [item for item in golden if item["id"] not in done]
    print(f"  squad: {len(remaining)} of {len(golden)} remaining", flush=True)

    for i, item in enumerate(remaining, 1):
        question = item["question"]
        gold_origin = mapping.get(item["gold_file"])
        gold_ids = [gold_origin] if gold_origin else []

        # retrieval seam
        retrieved = await pipeline.rag.retrieve(question, SQUAD_CHAT)
        retrieved_ids = [c.origin_source_id for c in retrieved]
        rmetrics = _retrieval_metrics(retrieved_ids, gold_ids)

        # agent seam
        started = time.perf_counter()
        answer = await pipeline.agent.ask(question, chat_id=SQUAD_CHAT)
        latency = (time.perf_counter() - started) * 1000.0
        cited_ids, cmetrics = _citations(answer.chunk_refs, gold_ids)

        history = await pipeline.agent.chat_history(SQUAD_CHAT)
        tool_calls, tool_rounds, _ = _agent_ops(history)
        await pipeline.reset_conversation(SQUAD_CHAT)

        res = SquadResult(
            id=item["id"],
            question=question,
            retrieved_ids=retrieved_ids,
            gold_ids=gold_ids,
            answer=answer.answer,
            gold_answers=item["gold_answers"],
            exact_match=metrics.em(answer.answer, item["gold_answers"]),
            f1=metrics.f1(answer.answer, item["gold_answers"]),
            cited_ids=cited_ids,
            latency_ms=latency,
            tool_rounds=tool_rounds,
            tool_calls=tool_calls,
        )
        res.__dict__.update(rmetrics)
        res.__dict__.update(cmetrics)
        res.grounded = bool(cmetrics["grounded"])

        # Judge inline (cached) so the on-disk record is complete the moment
        # the question is done; a crash then loses nothing.
        verdict = await judge_answer(
            pipeline.llm,
            question=question,
            prediction=res.answer,
            gold_answers=item["gold_answers"],
            context=item["gold_passage"],
        )
        res.judge_correct = verdict.correct
        res.judge_faithful = verdict.faithful

        _append_record(SQUAD_RESULTS, asdict(res))
        print(
            f"  [squad {i}/{len(remaining)}] em={res.exact_match} f1={res.f1:.2f} "
            f"rec5={res.recall_at_5:.2f} citr={res.citation_recall:.2f}",
            flush=True,
        )


# --- Spider ---


async def eval_spider(
    pipeline: Pipeline, golden: list[dict], mapping: dict[str, str]
) -> None:
    done = _done_ids(_load_records(SPIDER_RESULTS))
    remaining = [item for item in golden if item["id"] not in done]
    print(f"  spider: {len(remaining)} of {len(golden)} remaining", flush=True)

    for i, item in enumerate(remaining, 1):
        question = item["question"]
        gold_origin = mapping.get(item["gold_file"])
        gold_ids = [gold_origin] if gold_origin else []

        retrieved = await pipeline.rag.retrieve(question, SPIDER_CHAT)
        retrieved_ids = [c.origin_source_id for c in retrieved]
        rmetrics = _retrieval_metrics(retrieved_ids, gold_ids)

        started = time.perf_counter()
        answer = await pipeline.agent.ask(question, chat_id=SPIDER_CHAT)
        latency = (time.perf_counter() - started) * 1000.0
        cited_ids, cmetrics = _citations(answer.chunk_refs, gold_ids)

        history = await pipeline.agent.chat_history(SPIDER_CHAT)
        tool_calls, tool_rounds, sql_queries = _agent_ops(history)
        await pipeline.reset_conversation(SPIDER_CHAT)

        res = SpiderResult(
            id=item["id"],
            question=question,
            retrieved_ids=retrieved_ids,
            gold_ids=gold_ids,
            answer=answer.answer,
            gold_answers=item["gold_answers"],
            table_match=metrics.table_match(answer.answer, item["gold_answers"]),
            cited_ids=cited_ids,
            latency_ms=latency,
            tool_rounds=tool_rounds,
            sql_queries=sql_queries,
        )
        res.__dict__.update(rmetrics)
        res.__dict__.update(cmetrics)
        res.grounded = bool(cmetrics["grounded"])

        _append_record(SPIDER_RESULTS, asdict(res))
        print(
            f"  [spider {i}/{len(remaining)}] match={res.table_match} "
            f"rec5={res.recall_at_5:.2f} citr={res.citation_recall:.2f}",
            flush=True,
        )


# --- aggregation (over raw dict records) ---


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_squad(records: list[dict]) -> dict:
    n = len(records)
    judge_correct = [
        r["judge_correct"] for r in records if r.get("judge_correct") is not None
    ]
    judge_faithful = [
        r["judge_faithful"] for r in records if r.get("judge_faithful") is not None
    ]
    return {
        "questions": n,
        "retrieval": {
            "recall_at_5": _mean([r["recall_at_5"] for r in records]),
            "recall_at_10": _mean([r["recall_at_10"] for r in records]),
            "mrr": _mean([r["mrr"] for r in records]),
            "ndcg_at_5": _mean([r["ndcg_at_5"] for r in records]),
        },
        "answer": {
            "exact_match": _mean([r["exact_match"] for r in records]),
            "f1": _mean([r["f1"] for r in records]),
            "judge_correct": (_mean(judge_correct) if judge_correct else None),
            "judge_faithful": (_mean(judge_faithful) if judge_faithful else None),
        },
        "citation": {
            "precision": _mean([r["citation_precision"] for r in records]),
            "recall": _mean([r["citation_recall"] for r in records]),
            "f1": _mean([r["citation_f1"] for r in records]),
            "grounded_rate": _mean(
                [1.0 if r.get("grounded") else 0.0 for r in records]
            ),
        },
        "ops": {
            "avg_latency_ms": _mean([r["latency_ms"] for r in records]),
            "avg_tool_rounds": _mean([r["tool_rounds"] for r in records]),
            "tool_histogram": dict(
                sum((Counter(r["tool_calls"]) for r in records), Counter())
            ),
        },
    }


def aggregate_spider(records: list[dict]) -> dict:
    n = len(records)
    return {
        "questions": n,
        "retrieval": {
            "recall_at_5": _mean([r["recall_at_5"] for r in records]),
            "recall_at_10": _mean([r["recall_at_10"] for r in records]),
            "mrr": _mean([r["mrr"] for r in records]),
            "ndcg_at_5": _mean([r["ndcg_at_5"] for r in records]),
        },
        "answer": {
            "exact_table_match": _mean([r["table_match"] for r in records]),
        },
        "citation": {
            "precision": _mean([r["citation_precision"] for r in records]),
            "recall": _mean([r["citation_recall"] for r in records]),
            "f1": _mean([r["citation_f1"] for r in records]),
            "grounded_rate": _mean(
                [1.0 if r.get("grounded") else 0.0 for r in records]
            ),
        },
        "ops": {
            "avg_latency_ms": _mean([r["latency_ms"] for r in records]),
            "avg_tool_rounds": _mean([r["tool_rounds"] for r in records]),
            "sql_queries": sum(len(r["sql_queries"]) for r in records),
        },
    }


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _ordered(records: list[dict], golden: list[dict]) -> list[dict]:
    """Records in golden order (skip any golden id with no record yet)."""
    by_id = {r["id"]: r for r in records}
    return [by_id[item["id"]] for item in golden if item["id"] in by_id]


def _print_summary(name: str, agg: dict) -> None:
    print(f"\n=== {name} ({agg['questions']} questions) ===")
    r = agg["retrieval"]
    print(
        f"  retrieval: recall@5={r['recall_at_5']:.3f} recall@10={r['recall_at_10']:.3f} "
        f"mrr={r['mrr']:.3f} ndcg@5={r['ndcg_at_5']:.3f}"
    )
    a = agg.get("answer", {})
    if "exact_match" in a:
        jc = a.get("judge_correct")
        jf = a.get("judge_faithful")
        print(
            f"  answer:    exact_match={a['exact_match']:.3f} f1={a['f1']:.3f} "
            f"judge_correct={'%.3f' % jc if jc is not None else 'n/a'} "
            f"judge_faithful={'%.3f' % jf if jf is not None else 'n/a'}"
        )
    if "exact_table_match" in a:
        print(f"  answer:    exact_table_match={a['exact_table_match']:.3f}")
    c = agg["citation"]
    print(
        f"  citation: precision={c['precision']:.3f} recall={c['recall']:.3f} "
        f"f1={c['f1']:.3f} grounded_rate={c['grounded_rate']:.3f}"
    )
    o = agg["ops"]
    print(
        f"  ops:       latency={o['avg_latency_ms']:.0f}ms tool_rounds={o['avg_tool_rounds']:.2f}"
    )
    if "tool_histogram" in o:
        print(f"            tools={o['tool_histogram']}")
    if "sql_queries" in o:
        print(f"            sql_queries={o['sql_queries']}")


async def main(
    *,
    squad_passages: int = 48,
    spider_questions: int = 40,
    squad_limit: int | None = None,
    spider_limit: int | None = None,
    reingest: bool = False,
    rebuild: bool = True,
    clear: bool = False,
) -> None:
    from eval.src import corpus
    from eval.src.corpus import GOLDEN_SQUAD, GOLDEN_SPIDER

    if clear:
        for path in (SQUAD_RESULTS, SPIDER_RESULTS):
            if path.exists():
                path.unlink()

    if rebuild:
        corpus.build_all(
            squad_passages=squad_passages,
            squad_questions=1,
            spider_questions=spider_questions,
        )

    pipeline = Pipeline()
    await pipeline.setup()

    mapping = await pipeline.ingest_corpus(reingest=rebuild or reingest)

    squad = json.loads(GOLDEN_SQUAD.read_text(encoding="utf-8"))
    spider = json.loads(GOLDEN_SPIDER.read_text(encoding="utf-8"))
    if squad_limit:
        squad = squad[:squad_limit]
    if spider_limit:
        spider = spider[:spider_limit]

    missing_squad = [q["gold_file"] for q in squad if q["gold_file"] not in mapping]
    missing_spider = [q["gold_file"] for q in spider if q["gold_file"] not in mapping]
    if missing_squad or missing_spider:
        print(
            f"WARNING: {len(missing_squad)} SQuAD + {len(missing_spider)} Spider "
            f"questions reference files that are not ingested. Re-run with a rebuild.",
            flush=True,
        )

    print(
        f"Corpus ready: {len(mapping)} files. "
        f"Evaluating {len(squad)} SQuAD + {len(spider)} Spider questions.\n",
        flush=True,
    )

    await eval_squad(pipeline, squad, mapping)
    await eval_spider(pipeline, spider, mapping)

    squad_records = _ordered(_load_records(SQUAD_RESULTS), squad)
    spider_records = _ordered(_load_records(SPIDER_RESULTS), spider)
    squad_agg = aggregate_squad(squad_records)
    spider_agg = aggregate_spider(spider_records)

    _write(RESULTS_DIR / "squad.json", squad_records)
    _write(RESULTS_DIR / "spider.json", spider_records)
    _write(SUMMARY, {"squad": squad_agg, "spider": spider_agg})

    _print_summary("SQuAD (text / retrieval / answer / citation)", squad_agg)
    _print_summary("Spider (table / SQL / retrieval / citation)", spider_agg)
    print(f"\nFull results: {RESULTS_DIR}/")

    await pipeline.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG evaluation.")
    parser.add_argument(
        "--squad-passages",
        type=int,
        default=48,
        help="Number of SQuAD passages to ingest (corpus size).",
    )
    parser.add_argument(
        "--spider-questions",
        type=int,
        default=40,
        help="Number of Spider questions (tables) to ingest.",
    )
    parser.add_argument(
        "--squad",
        type=int,
        default=None,
        help="Limit how many SQuAD questions to evaluate.",
    )
    parser.add_argument(
        "--spider",
        type=int,
        default=None,
        help="Limit how many Spider questions to evaluate.",
    )
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Re-ingest even if the corpus is unchanged.",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Reuse the existing corpus/golden sets (no rebuild, gap-fill only).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Discard prior scored results before running (a fresh pass).",
    )
    args = parser.parse_args()

    asyncio.run(
        main(
            squad_passages=args.squad_passages,
            spider_questions=args.spider_questions,
            squad_limit=args.squad,
            spider_limit=args.spider,
            reingest=args.reingest,
            rebuild=not args.no_rebuild,
            clear=args.clear,
        )
    )
