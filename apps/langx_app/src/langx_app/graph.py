from __future__ import annotations

from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_qdrant import QdrantVectorStore
from langgraph.graph import END, START, StateGraph

from langx_app.chat_models import create_chat_model
from langx_app.config import LangxRagSettings
from langx_app.prompting import create_prompt, format_documents
from langx_app.retrieval import open_vector_store


class RagGraphState(TypedDict):
    question: str
    documents: NotRequired[list[Document]]
    answer: NotRequired[str]


def create_rag_graph(
    settings: LangxRagSettings,
) -> tuple[QdrantVectorStore, Runnable]:
    vector_store = open_vector_store(settings)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": settings.default_top_k},
    )
    answer_chain = (
        create_prompt()
        | create_chat_model(settings)
        | StrOutputParser()
    )

    def retrieve(state: RagGraphState) -> dict[str, object]:
        documents = retriever.invoke(state["question"])
        return {"documents": documents}

    def generate(state: RagGraphState) -> dict[str, object]:
        context = format_documents(state.get("documents", []))
        answer = answer_chain.invoke(
            {
                "context": context,
                "question": state["question"],
            }
        )
        return {"answer": answer}

    builder = StateGraph(RagGraphState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return vector_store, builder.compile()
