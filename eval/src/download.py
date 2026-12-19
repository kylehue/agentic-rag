"""Download the evaluation datasets from HuggingFace.

Two real datasets are used, one per gradeable path of the system:

- SQuAD (rajpurkar/squad, validation): Wikipedia passages with extractive QA. Exercises the text retrieval leg and the answer/citation path.
- Spider TableQA (vaishali/spider-tableQA, validation): table questions with exact ground-truth results. Exercises the table/SQL path (the agent runs SQL over the ingested CSV).

Only the `HF_TOKEN` (read from `.env`) is needed for SQuAD, which is gated.
Everything is saved as parquet under `eval/data/raw/` and reused on re-runs,
so the harness never re-downloads.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# (dataset, split, the single parquet shard that holds it)
SQUAD_VALIDATION = (
    "rajpurkar/squad",
    "plain_text/validation-00000-of-00001.parquet",
)
SPIDER_VALIDATION = (
    "vaishali/spider-tableQA",
    "data/validation-00000-of-00001-f257c213a68a6edc.parquet",
)


def _hf_token() -> str | None:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    return os.environ.get("HF_TOKEN") or None


def _hub_download(repo: str, path: str) -> Path:
    return Path(hf_hub_download(repo, path, repo_type="dataset", token=_hf_token()))


def ensure_raw() -> dict[str, Path]:
    """The raw dataset files, downloaded only when not already on disk (so a
    run with the files present works offline)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "squad": _ensure(SQUAD_VALIDATION, RAW_DIR / "squad_validation.parquet"),
        "spider": _ensure(SPIDER_VALIDATION, RAW_DIR / "spider_validation.parquet"),
    }


def _ensure(source: tuple[str, str], dest: Path) -> Path:
    if dest.exists() and not dest.is_symlink():
        return dest
    return _to_raw(_hub_download(*source), dest)


def _to_raw(downloaded: Path, dest: Path) -> Path:
    """Land the file at `dest` as real bytes (the download may be a symlink
    into the HF cache, which would break once moved)."""
    if dest.exists() and dest.resolve() == downloaded.resolve():
        return dest
    shutil.copyfile(downloaded, dest)
    return dest


if __name__ == "__main__":
    paths = ensure_raw()
    for name, path in paths.items():
        print(f"{name}: {path} ({path.stat().st_size / 1e6:.1f} MB)")
