"""Knows how much of a chunk an embedding model really reads."""

from __future__ import annotations

import json
import os
from typing import Any

from tokenizers import Tokenizer

from .errors import RagblindError


class Model:
    """A tokenizer and the number of tokens the model reads, special tokens included."""

    def __init__(self, name: str, tokenizer: Tokenizer, limit: int):
        self.name = name
        self.limit = limit
        self._tokenizer = tokenizer
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._special = tokenizer.num_special_tokens_to_add(False)
        if limit <= self._special:
            raise RagblindError(f"The limit must be larger than {self._special} tokens")

    @classmethod
    def load(cls, name: str, limit: int | None = None) -> Model:
        """Loads only the tokenizer and settings, not the model. ``name`` is a Hugging Face name or a folder."""
        path = _file(name, "tokenizer.json")
        if not path:
            raise RagblindError(f"Could not find tokenizer.json for {name!r}. Check the name and your internet connection.")
        limit = limit or _limit(name)
        if not limit:
            raise RagblindError(f"{name} doesn't say how many tokens it reads. Pass --limit, using the number from its model page.")
        return cls(name, Tokenizer.from_file(path), limit)

    @classmethod
    def of(cls, model: Any, limit: int | None = None) -> Model:
        """Accepts a name, a Model or a loaded SentenceTransformer."""
        if isinstance(model, Model):
            return model
        if isinstance(model, str):
            return cls.load(model, limit)
        fast = getattr(getattr(model, "tokenizer", None), "backend_tokenizer", None)
        if fast is None:
            raise RagblindError("model must be a Hugging Face name, a folder, a Model or a SentenceTransformer")
        limit = limit or model.max_seq_length
        # Work on a copy, so that the caller's tokenizer keeps its settings.
        return cls(type(model).__name__, Tokenizer.from_str(fast.to_str()), limit)

    def visible(self, text: str) -> tuple[int, int]:
        """Returns where the model stops reading, as a position in the text, and the number of tokens in the text."""
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        room = self.limit - self._special
        count = len(encoded.ids)
        return (len(text) if count <= room else encoded.offsets[room - 1][1]), count + self._special


def _file(name: str, file: str) -> str | None:
    if os.path.isdir(name):
        path = os.path.join(name, file)
        return path if os.path.exists(path) else None
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(name, file)
    except Exception:  # not found, no network, private: the caller explains it
        return None


def _limit(name: str) -> int | None:
    for file, keys in (
        ("sentence_bert_config.json", ["max_seq_length"]),  # what sentence-transformers uses
        ("tokenizer_config.json", ["model_max_length", "max_length"]),
        ("config.json", ["max_position_embeddings"]),
    ):
        path = _file(name, file)
        if not path:
            continue
        with open(path, encoding="utf-8") as f:
            settings = json.load(f)
        for key in keys:
            value = settings.get(key)
            # Some models store 10^30 here, which means "nobody filled this in".
            if isinstance(value, int) and 0 < value < 1_000_000:
                return value
    return None
