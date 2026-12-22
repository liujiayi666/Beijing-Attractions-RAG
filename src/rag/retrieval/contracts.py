from typing import Protocol

from rag.retrieval.retriever import RetrievedChunk


class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]: ...

    def close(self) -> None: ...
