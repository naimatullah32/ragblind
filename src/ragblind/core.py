"""Follows every word of the documents into the chunks, and into the part of a chunk that the model reads."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from . import chunks as chunk_sources
from . import documents as document_sources
from .errors import RagblindError
from .model import Model

RUN = 5  # words in a row that must match
# Chinese, Japanese and Korean have no spaces, so each character counts as a word.
_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]|[^\W_\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]+")

SEEN, CUT, MISSING, GARBLED = "seen", "cut", "missing", "garbled"


@dataclass
class Lost:
    page: int
    reason: str  # cut, missing or garbled
    words: int
    text: str


@dataclass
class DocumentReport:
    name: str
    words: int
    seen: int
    cut: int  # in a chunk, but after the point where the model stops reading
    missing: int  # in no chunk
    garbled: int  # in the PDF as nonsense
    pages_without_text: list[int]
    lost: list[Lost] = field(default_factory=list)

    @property
    def invisible(self) -> float:
        return 1 - self.seen / self.words if self.words else 0.0


@dataclass
class Report:
    model: str
    limit: int
    chunks: int
    chunks_cut: int
    longest_chunk: int
    safe_characters: int | None
    documents: list[DocumentReport]

    @property
    def words(self) -> int:
        return sum(d.words for d in self.documents)

    def share(self, what: str) -> float:
        """Part of all words that are "cut", "missing" or "garbled"."""
        return sum(getattr(d, what) for d in self.documents) / self.words if self.words else 0.0

    @property
    def invisible(self) -> float:
        return 1 - sum(d.seen for d in self.documents) / self.words if self.words else 0.0

    def as_dict(self) -> dict:
        data = asdict(self)
        data["invisible"] = round(self.invisible, 4)
        for d, report in zip(data["documents"], self.documents):
            d["invisible"] = round(report.invisible, 4)
        return data


def _words(text: str) -> list[tuple[str, int, int]]:
    """Words with their position. Ligatures and capitals don't count as differences."""
    found = []
    for m in _WORD.finditer(text):
        found.append((unicodedata.normalize("NFKC", m[0]).casefold(), m.start(), m.end()))
    return found


class _Runs:
    """Remembers every run of words that occurs in some texts."""

    def __init__(self):
        self.full: set[int] = set()
        self.short: dict[int, set[tuple[str, ...]]] = {n: set() for n in range(1, RUN)}

    def add(self, words: list[str]) -> None:
        if len(words) < RUN:
            if words:
                self.short[len(words)].add(tuple(words))
            return
        for i in range(len(words) - RUN + 1):
            self.full.add(hash(tuple(words[i : i + RUN])))

    def mark(self, words: list[str]) -> bytearray:
        """1 for each word that is part of a known run."""
        marks = bytearray(len(words))
        for i in range(len(words) - RUN + 1):
            if hash(tuple(words[i : i + RUN])) in self.full:
                marks[i : i + RUN] = b"\x01" * RUN
        for size, known in self.short.items():
            if known:
                for i in range(len(words) - size + 1):
                    if tuple(words[i : i + size]) in known:
                        marks[i : i + size] = b"\x01" * size
        return marks


def check(documents: Any, chunks: Iterable[Any], model: Any, *, limit: int | None = None, passages: int = 5) -> Report:
    """
    documents: a file, a folder, or a list of them (PDF, text, Markdown)
    chunks:    the texts you embed: strings, dicts, LangChain Documents or LlamaIndex nodes
    model:     a Hugging Face name, a folder, or a loaded SentenceTransformer
    """
    model = Model.of(model, limit)
    texts = chunk_sources.texts_of(chunks)
    if not texts:
        raise RagblindError("There are no chunks")
    sources = document_sources.read(documents)

    read_by_model, anywhere = _Runs(), _Runs()
    lengths, density, cut_chunks = [], [], 0
    for text in texts:
        end, tokens = model.visible(text)
        lengths.append(tokens)
        if tokens > 20:
            density.append(len(text) / tokens)
        words = _words(text)
        anywhere.add([w for w, _, _ in words])
        if end < len(text):
            cut_chunks += 1
        read_by_model.add([w for w, _, stop in words if stop <= end])

    reports = []
    for source in sources:
        words, places = [], []
        nonsense: list[Lost] = []
        for page in source.pages:
            if page.problem == "garbled":
                # Nonsense can't be split into words, so estimate: 5 letters per word.
                size = max(1, len("".join(page.text.split())) // 5)
                shown = "".join("\ufffd" if unicodedata.category(c)[0] == "C" and not c.isspace() else c for c in page.text)
                nonsense.append(Lost(page.number, GARBLED, size, " ".join(shown.split())[:300]))
                continue
            for word, start, stop in _words(page.text):
                words.append(word)
                places.append((page, start, stop))
        seen, known = read_by_model.mark(words), anywhere.mark(words)
        state = [SEEN if s else CUT if k else MISSING for s, k in zip(seen, known)]
        garbled = sum(n.words for n in nonsense)
        report = DocumentReport(
            source.name, len(words) + garbled, state.count(SEEN), state.count(CUT), state.count(MISSING), garbled,
            [p.number for p in source.pages if p.problem == "no text"],
        )
        report.lost = sorted(nonsense + _longest(state, places, passages), key=lambda n: -n.words)[:passages]
        reports.append(report)

    safe = None
    if density:
        # Leave room for passages with short tokens, such as numbers and code.
        dense = statistics.quantiles(density, n=20)[0] if len(density) > 1 else density[0]
        safe = max(50, int(dense * model.limit * 0.9) // 50 * 50)
    return Report(model.name, model.limit, len(texts), cut_chunks, max(lengths), safe, reports)


def _longest(state: list[str], places: list, count: int) -> list[Lost]:
    runs, start = [], 0
    for i in range(1, len(state) + 1):
        same = i < len(state) and state[i] == state[start] and places[i][0] is places[start][0]
        if not same:
            if state[start] != SEEN:
                runs.append((i - start, start, i - 1))
            start = i
    runs.sort(key=lambda r: (-r[0], r[1]))
    lost = []
    for size, first, last in runs[:count]:
        page, begin, _ = places[first]
        text = " ".join(page.text[begin : places[last][2]].split())
        lost.append(Lost(page.number, state[first], size, text[:300]))
    return lost
