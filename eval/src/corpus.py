"""Build the ingested corpus and the golden question sets from the raw datasets.

SQuAD: each distinct Wikipedia passage becomes one ``.txt`` file; a question's retrieval gold is that passage's file. Answer gold is the extractive span. Spider: each table becomes one ``.csv`` file; a question's retrieval gold is that table's file, and answer gold is the exact query result values.

The golden sets reference corpus files by filename. After ingestion the harness maps filename -> origin_source_id, so the golden sets stay decoupled from the auto-generated chunk/source ids.

Sampling is seeded, so a rebuild produces the same corpus and questions.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from re import sub

import pandas as pd

from eval.src.download import ensure_raw

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CORPUS_SQUAD_DIR = DATA_DIR / "corpus" / "squad"
CORPUS_SPIDER_DIR = DATA_DIR / "corpus" / "spider"
GOLDEN_SQUAD = DATA_DIR / "golden" / "squad.json"
GOLDEN_SPIDER = DATA_DIR / "golden" / "spider.json"

DEFAULT_SEED = 1337


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _clear_dir(path: Path, pattern: str) -> None:
    """Create the dir and remove its existing files matching `pattern` so a
    rebuild produces exactly the requested corpus (no stale files)."""
    path.mkdir(parents=True, exist_ok=True)
    for stale in path.glob(pattern):
        stale.unlink()


def _squad_passage_id(example_id: str) -> str:
    # SQuAD ids are "<passage_id>-<question_index>".
    return example_id.rsplit("-", 1)[0]


def _sanitize_table_name(name: str) -> str:
    # A valid SQL identifier, used as the csv file stem (and thus the table
    # name the agent queries).
    cleaned = sub(r"[^0-9A-Za-z_]+", "_", name).strip("_")
    return cleaned or "table"


# --- SQuAD ---


def build_squad_corpus(
    squad_path: Path,
    *,
    n_passages: int,
    n_questions_per_passage: int,
    seed: int,
) -> int:
    """Write one txt per sampled passage and the golden question set."""
    df = pd.read_parquet(squad_path)
    rng = random.Random(seed)

    # Group questions by passage (deduped on the passage id).
    by_passage: dict[str, list[dict]] = defaultdict(list)
    for row in df.to_dict("records"):
        pid = _squad_passage_id(str(row["id"]))
        by_passage[pid].append(row)

    # Only passages with at least one answerable question.
    answerable = {
        pid: rows
        for pid, rows in by_passage.items()
        if any(
            (
                ex["answers"]["text"] is not None
                and len(ex["answers"]["text"]) > 0
                and ex["answers"]["text"][0].strip()
            )
            for ex in rows
        )
    }
    passage_ids = list(answerable.keys())
    rng.shuffle(passage_ids)
    picked = passage_ids[:n_passages]

    # Rebuild the corpus from scratch so it matches the requested size (a
    # prior run may have written more files than this one will).
    _clear_dir(CORPUS_SQUAD_DIR, "*.txt")
    golden: list[dict] = []
    for pid in picked:
        filename = f"squad_{pid}.txt"
        context = answerable[pid][0]["context"]
        # A markdown title so unstructured emits a Title element and chunks by
        # title; the passage body follows.
        (CORPUS_SQUAD_DIR / filename).write_text(
            f"# SQuAD passage {pid}\n\n{context}\n",
            encoding="utf-8",
        )

        questions = [
            ex
            for ex in answerable[pid]
            if ex["answers"]["text"] is not None
            and len(ex["answers"]["text"]) > 0
            and ex["answers"]["text"][0].strip()
        ]
        rng.shuffle(questions)
        for ex in questions[:n_questions_per_passage]:
            golden.append(
                {
                    "id": str(ex["id"]),
                    "question": str(ex["question"]),
                    "gold_answers": list(ex["answers"]["text"]),
                    "gold_passage_id": pid,
                    "gold_file": filename,
                    "gold_passage": context,
                }
            )

    _write_json(GOLDEN_SQUAD, golden)
    return len(golden)


# --- Spider ---


def _table_from_example(example: dict) -> tuple[str, list[str], list[list]]:
    """(table_name, columns, rows) from a Spider example's single table."""
    raw = json.loads(example["tables"][0])
    columns = [str(c) for c in raw["columns"]]
    rows = [list(row) for row in raw["data"]]
    table_name = str(example["table_names"][0])
    return table_name, columns, rows


def _answer_values(example: dict) -> list[str]:
    """The ground-truth result values (a list of strings, one per cell)."""
    raw = json.loads(example["answer"])
    values: list[str] = []
    for row in raw.get("data", []):
        for cell in row:
            values.append(str(cell))
    return values


def build_spider_corpus(
    spider_path: Path,
    *,
    n_questions: int,
    seed: int,
) -> int:
    """Write one csv per distinct table and the golden question set."""
    df = pd.read_parquet(spider_path)
    rng = random.Random(seed)

    examples = df.to_dict("records")
    # Single-table questions only: the CSV path is one table per source, and
    # multi-table questions would need a workbook (out of scope here).
    single = [ex for ex in examples if len(ex["table_names"]) == 1]
    rng.shuffle(single)

    # De-duplicate tables so we write each table's csv once.
    seen_tables: dict[str, str] = {}
    golden: list[dict] = []
    _clear_dir(CORPUS_SPIDER_DIR, "*.csv")
    for ex in single:
        table_name, columns, rows = _table_from_example(ex)
        stem = _sanitize_table_name(table_name)
        if stem not in seen_tables:
            seen_tables[stem] = stem
            filename = f"{stem}.csv"
            with (CORPUS_SPIDER_DIR / filename).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                writer.writerows(rows)
        filename = f"{stem}.csv"
        golden.append(
            {
                "id": f"spider-{len(golden)}-{stem}",
                "question": str(ex["question"]),
                "gold_table_name": stem,
                "gold_file": filename,
                "gold_columns": json.loads(ex["answer"])["columns"],
                "gold_answers": _answer_values(ex),
            }
        )
        if len(golden) >= n_questions:
            break

    _write_json(GOLDEN_SPIDER, golden)
    return len(golden)


def build_all(
    *,
    seed: int = DEFAULT_SEED,
    squad_passages: int = 48,
    squad_questions: int = 6,
    spider_questions: int = 40,
) -> dict[str, int]:
    raw = ensure_raw()
    n_squad = build_squad_corpus(
        raw["squad"],
        n_passages=squad_passages,
        n_questions_per_passage=squad_questions,
        seed=seed,
    )
    n_spider = build_spider_corpus(
        raw["spider"],
        n_questions=spider_questions,
        seed=seed + 1,
    )
    return {"squad_questions": n_squad, "spider_questions": n_spider}


if __name__ == "__main__":
    counts = build_all()
    print(counts)
