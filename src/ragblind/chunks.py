"""Gets chunk texts out of the places people keep them."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

from .errors import RagblindError

_KEYS = ("page_content", "text", "content", "document", "chunk")


def text_of(chunk: Any) -> str:
    """Accepts a string, a dict, a LangChain Document or a LlamaIndex node."""
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, dict):
        for key in _KEYS:
            if isinstance(chunk.get(key), str):
                return chunk[key]
        raise RagblindError(f"A chunk has none of these fields: {', '.join(_KEYS)}")
    for key in ("page_content", "text"):
        value = getattr(chunk, key, None)
        if isinstance(value, str):
            return value
    raise RagblindError(f"Can't read the text of a {type(chunk).__name__}")


def texts_of(chunks: Iterable[Any]) -> list[str]:
    if isinstance(chunks, (str, dict)):
        raise RagblindError("chunks must be a list")
    return [text_of(c) for c in chunks]


def load_jsonl(path: str | os.PathLike) -> list[str]:
    """One chunk per line, or one JSON list."""
    try:
        with open(path, encoding="utf-8-sig") as file:
            data = file.read()
    except (OSError, UnicodeDecodeError) as error:
        raise RagblindError(f"Could not read the chunks: {error}") from None
    try:
        if data.lstrip().startswith("["):
            return texts_of(json.loads(data))
        return texts_of(json.loads(line) for line in data.split("\n") if line.strip())
    except json.JSONDecodeError as error:
        raise RagblindError(f"{path} is not valid JSON or JSONL: {error}") from None


def load_chroma(path: str | os.PathLike, collection: str) -> list[str]:
    """Reads the stored chunk texts of a Chroma collection. Changes nothing."""
    try:
        import chromadb
    except ImportError:
        raise RagblindError('Reading Chroma needs: pip install "ragblind[chroma]"') from None
    if not os.path.exists(os.path.join(path, "chroma.sqlite3")):
        raise RagblindError(f"No Chroma database in {path}")
    client = chromadb.PersistentClient(path=str(path), settings=chromadb.Settings(anonymized_telemetry=False))
    names = [c.name for c in client.list_collections()]
    if collection not in names:
        raise RagblindError(f"No collection {collection!r}. There are: {', '.join(names) or 'none'}")
    stored = client.get_collection(collection)
    texts: list[str] = []
    for start in range(0, stored.count(), 1000):
        texts += [t for t in stored.get(include=["documents"], limit=1000, offset=start)["documents"] if t]
    if not texts:
        raise RagblindError(f"Collection {collection!r} has no stored texts")
    return texts
