from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from study_assistant.rag.retriever import Chunk, SimpleHybridRetriever


@dataclass
class RetrievalResult:
    context_text: str
    sources: List[str]


class RAGPipeline:
    def __init__(self) -> None:
        self._retriever = SimpleHybridRetriever()

    def index_documents(self, docs: List[Tuple[str, str]]) -> int:
        self._retriever.index(docs)
        return len(docs)

    def get_context(self, query: str, top_k: int = 4) -> RetrievalResult:
        chunks: List[Chunk] = self._retriever.search(query=query, top_k=top_k)
        if not chunks:
            return RetrievalResult(context_text="", sources=[])

        context_lines = []
        sources = []
        for idx, chunk in enumerate(chunks, start=1):
            context_lines.append(f"[Source {idx}: {chunk.source}]\n{chunk.text}")
            sources.append(chunk.source)

        return RetrievalResult(context_text="\n\n".join(context_lines), sources=sources)

