from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from langx_app.config import LangxRagSettings
from langx_app.embeddings import create_embeddings
from langx_app.ids import point_id_for_chunk
from langx_app.ingestion import load_documents

# Retain the persisted collection name so existing local data remains usable.
COLLECTION_NAME = "langchain_attractions_v1"


def prepare_documents(documents: Sequence[Document]) -> list[Document]:
    prepared: list[Document] = []

    for document in documents:
        chunk_id = document.metadata.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("LangChain Document 缺少稳定 chunk_id")

        prepared.append(
            Document(
                id=point_id_for_chunk(chunk_id),
                page_content=document.page_content,
                metadata=dict(document.metadata),
            )
        )

    return prepared


def build_vector_store(
    settings: LangxRagSettings,
    documents: Sequence[Document] | None = None,
) -> QdrantVectorStore:
    source_documents = (
        list(documents)
        if documents is not None
        else load_documents(settings)
    )
    prepared = prepare_documents(source_documents)
    embeddings = create_embeddings(settings)
    settings.qdrant_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return QdrantVectorStore.from_documents(
        documents=prepared,
        embedding=embeddings,
        path=str(settings.qdrant_path),
        collection_name=COLLECTION_NAME,
    )
