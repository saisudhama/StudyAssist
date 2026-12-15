from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class Chunk:
    source: str
    text: str


class SimpleHybridRetriever:
    """A lightweight lexical retriever; can be replaced by vector DB later."""

    def __init__(self) -> None:
        self._chunks: List[Chunk] = []
        self._doc_freq: Dict[str, int] = defaultdict(int)
        self._term_counts: List[Counter[str]] = []

    def index(self, documents: Iterable[Tuple[str, str]], chunk_size: int = 800) -> None:
        self._chunks.clear()
        self._doc_freq.clear()
        self._term_counts.clear()

        for source, content in documents:
            for chunk_text in _chunk_text(content, chunk_size=chunk_size):
                chunk = Chunk(source=source, text=chunk_text)
                self._chunks.append(chunk)

        for chunk in self._chunks:
            tokens = _tokenize(chunk.text)
            term_count = Counter(tokens)
            self._term_counts.append(term_count)
            for token in term_count.keys():
                self._doc_freq[token] += 1

    def search(self, query: str, top_k: int = 4) -> List[Chunk]:
        if not self._chunks:
            return []

        query_tokens = _tokenize(query)
        scores: List[Tuple[float, int]] = []
        total_docs = len(self._chunks)

        for idx, term_count in enumerate(self._term_counts):
            score = 0.0
            for token in query_tokens:
                tf = term_count.get(token, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(token, 1)
                idf = math.log(1 + (total_docs / df))
                score += tf * idf
            if score > 0:
                scores.append((score, idx))

        scores.sort(reverse=True)
        return [self._chunks[idx] for _, idx in scores[:top_k]]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def _chunk_text(text: str, chunk_size: int = 800) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    current: List[str] = []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= chunk_size:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))
    return chunks

