from __future__ import annotations

from langchain_qdrant import QdrantVectorStore

from langx_app.config import LangxRagSettings
from langx_app.embeddings import create_embeddings
from langx_app.indexing import COLLECTION_NAME


def open_vector_store(
    settings: LangxRagSettings,
) -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        embedding=create_embeddings(settings),
        path=str(settings.qdrant_path),
        collection_name=COLLECTION_NAME,
    )
