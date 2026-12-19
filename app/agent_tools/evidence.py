import re

# The citation marker the model writes in its answer: #[1], #[2], ...
CITE_PATTERN = re.compile(r"#\[(\d+)\]")


class EvidenceIndex:
    """A per-chat map from a small integer to a real chunk.

    Chunk-surfacing tools register the chunks they return and get back an
    integer to show the model (``[1]``, ``[2]``, ...); the service later
    resolves the integers the model actually cited back to real ids. The same
    chunk (by origin + chunk id) always maps to the same integer, so a chunk
    the model sees twice carries one number. The index is saved with the
    chat's thread (`to_dict` / `load`), so numbers from earlier turns stay
    valid for the whole conversation.
    """

    def __init__(self) -> None:
        self._by_chunk: dict[tuple[str, str], int] = {}
        self._by_index: dict[int, tuple[str, str]] = {}

    def register(self, origin_source_id: str, chunk_id: str) -> int:
        key = (origin_source_id, chunk_id)
        if key in self._by_chunk:
            return self._by_chunk[key]
        index = max(self._by_index, default=0) + 1
        self._by_chunk[key] = index
        self._by_index[index] = key
        return index

    def get(self, index: int) -> tuple[str, str] | None:
        """The (origin_source_id, chunk_id) behind an index, or None."""
        return self._by_index.get(index)

    def to_dict(self) -> dict[str, list[str]]:
        """A JSON-safe copy, for the checkpointed thread state."""
        return {str(index): list(key) for index, key in self._by_index.items()}

    def load(self, data: dict[str, list[str]] | None) -> None:
        """Restore what `to_dict` saved (entries already present win)."""
        for raw_index, (origin_source_id, chunk_id) in (data or {}).items():
            index = int(raw_index)
            key = (origin_source_id, chunk_id)
            if index in self._by_index or key in self._by_chunk:
                continue
            self._by_index[index] = key
            self._by_chunk[key] = index


def resolve_citations(
    answer: str, evidence: EvidenceIndex
) -> dict[str, dict[str, str]]:
    """The evidence the answer actually cited.

    Scans the answer for ``#[n]`` markers and resolves each to the real
    ``{chunk_id, origin_source_id}`` the evidence index holds. A marker that
    was never surfaced is dropped, and chunks that were surfaced but not cited
    are omitted, so the result is exactly the evidence the answer relies on.
    Keyed by the marker (``"#[1]"``) so a client can map answer text straight
    to ids.
    """
    refs: dict[str, dict[str, str]] = {}
    for match in CITE_PATTERN.finditer(answer):
        hit = evidence.get(int(match.group(1)))
        if hit is None:
            continue
        origin_source_id, chunk_id = hit
        refs.setdefault(
            match.group(0),
            {"chunk_id": chunk_id, "origin_source_id": origin_source_id},
        )
    return refs
