from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_qdrant import QdrantVectorStore

from langx_app.chat_models import create_chat_model
from langx_app.config import LangxRagSettings
from langx_app.prompting import create_prompt, format_documents
from langx_app.retrieval import open_vector_store


def create_rag_chain(
    settings: LangxRagSettings,
) -> tuple[QdrantVectorStore, Runnable]:
    vector_store = open_vector_store(settings)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": settings.default_top_k},
    )

    prompt = create_prompt()
    chat_model = create_chat_model(settings)
    parser = StrOutputParser()

    chain = (
        RunnableParallel(
            {
                "context": (
                    retriever
                    | RunnableLambda(format_documents)
                ),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | chat_model
        | parser
    )

    return vector_store, chain
