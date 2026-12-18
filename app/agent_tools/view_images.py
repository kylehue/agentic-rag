from app.agent_tools.base import AgentTool
from app.agent_tools.common import object_schema
from app.database import CHUNK_TABLE_NAME, DOCUMENT_METADATA_TABLE_NAME
from app.llm.base import ChatMessage

# Each image is one vision call; a handful per tool call is plenty.
MAX_IMAGES_PER_CALL = 6


class ViewImagesTool(AgentTool):
    """View one or more images by source_id and get a detailed description."""

    @property
    def name(self) -> str:
        return "view_images"

    @property
    def description(self) -> str:
        return (
            "View the given images (by source_id) and get a detailed "
            "description of what each shows. Use it when a search result is an "
            "image and you need to understand its content to answer."
        )

    @property
    def parameters(self) -> dict:
        return object_schema(
            {
                "source_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "The source_id of each image to view, as shown in the "
                        "search results."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "Why you need to view the image(s): what you are trying "
                        "to find, read, describe, or analyze in them (e.g. 'read "
                        "the total in the chart', 'find the error message', "
                        "'describe the scene'). This focuses the description."
                    ),
                },
            },
            ["source_ids", "reason"],
        )

    def create_executor(self, rag_service, context):
        async def execute(arguments: dict) -> str:
            source_ids = arguments.get("source_ids") or []
            if isinstance(source_ids, str):
                source_ids = [source_ids]
            if not source_ids:
                return "No source_ids were given."
            reason = str(arguments.get("reason", "")).strip()

            descriptions = []
            if len(source_ids) > MAX_IMAGES_PER_CALL:
                descriptions.append(
                    f"Only the first {MAX_IMAGES_PER_CALL} images were viewed; "
                    "call the tool again for the rest."
                )
                source_ids = source_ids[:MAX_IMAGES_PER_CALL]
            for source_id in source_ids:
                source_id, image = await _resolve_image(
                    rag_service, str(source_id), context.chat_id
                )
                if image is None:
                    descriptions.append(
                        f"source_id={source_id}: image not found."
                        + await _images_hint(rag_service, context.chat_id)
                    )
                    continue
                if not image.mime_type.startswith("image/"):
                    descriptions.append(
                        f"source_id={source_id}: not an image "
                        f"({image.mime_type}); use search_documents for its text."
                    )
                    continue
                prompt = (
                    "Describe this image in detail: its subject, any visible "
                    "text or labels, charts, and relevant context."
                )
                if reason:
                    prompt = (
                        f"You need to view this image in order to: {reason}. "
                        "Describe it in detail with that goal in mind: its "
                        "subject, any relevant text or labels, charts, numbers, "
                        "and context."
                    )
                result = await rag_service.llm.complete(
                    [ChatMessage(role="user", content=[image, prompt])]
                )
                # The description is evidence like a search result: register
                # the image's chunk so the answer can cite what it saw.
                marker = await _register_image(rag_service, source_id, context)
                cite = (
                    f"\n(Cite what you take from this description with {marker.strip()}.)"
                    if marker
                    else ""
                )
                descriptions.append(
                    f"{marker}source_id={source_id}:\n{result.content.strip()}{cite}"
                )

            return "\n\n".join(descriptions)

        return execute


async def _resolve_image(rag_service, given_id: str, chat_id: str | None):
    """(source_id, image) for an image's source id, or for one of its chunk
    ids (models sometimes pass a result's chunk_id); (given_id, None) when
    neither leads to an image in the chat."""
    image = await rag_service.get_image(given_id, chat_id)
    if image is not None:
        return given_id, image
    row = await rag_service.sql_storage.get(
        CHUNK_TABLE_NAME, condition=lambda t: t.c.chunk_id == given_id
    )
    if row is None or (chat_id is not None and row.get("chat_id") != chat_id):
        return given_id, None
    return row["source_id"], await rag_service.get_image(row["source_id"], chat_id)


async def _register_image(rag_service, source_id: str, context) -> str:
    """Register the image's own chunk as citable evidence; returns its
    marker prefix ("#[n] "), or "" when the chunk can't be found."""
    rows = await rag_service.sql_storage.get_all(
        CHUNK_TABLE_NAME,
        condition=lambda t: (t.c.source_id == source_id)
        & (t.c.chat_id == context.chat_id if context.chat_id else t.c.id.isnot(None)),
    )
    if not rows:
        return ""
    # Prefer the image chunk over its description chunk (both share a key).
    row = next((r for r in rows if not r.get("text")), rows[0])
    index = context.evidence.register(
        row.get("origin_source_id") or source_id, row["chunk_id"]
    )
    return f"#[{index}] "


async def _images_hint(rag_service, chat_id: str | None) -> str:
    """The chat's images by name, so the model can retry with a real id."""
    if chat_id is None:
        return ""
    documents = await rag_service.sql_storage.get_all(
        DOCUMENT_METADATA_TABLE_NAME, condition=lambda t: t.c.chat_id == chat_id
    )
    images = [
        f'source_id={d["source_id"]} (file="{d["file_orig_filename"]}")'
        for d in documents
        if str(d.get("file_content_type", "")).startswith("image/")
    ][:20]
    if not images:
        return " This chat has no images."
    return " Images in this chat: " + "; ".join(images) + "."
