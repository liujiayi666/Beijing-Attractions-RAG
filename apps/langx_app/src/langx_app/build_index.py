from __future__ import annotations

from langx_app.config import LangxRagSettings
from langx_app.indexing import COLLECTION_NAME, build_vector_store
from langx_app.ingestion import load_documents


def main() -> None:
    settings = LangxRagSettings()
    documents = load_documents(settings)

    store = build_vector_store(settings, documents)

    try:
        collection = store.client.get_collection(COLLECTION_NAME)

        print("collection:", COLLECTION_NAME)
        print("documents:", len(documents))
        print("points:", collection.points_count)

        results = store.similarity_search_with_score(
            "天坛占地多少公顷？",
            k=3,
        )

        print("\nsearch results:")

        for document, score in results:
            print(
                "score=", round(float(score), 4),
                "doc_id=", document.metadata.get("doc_id"),
                "h2=", document.metadata.get("h2"),
                "content=", document.page_content[:100].replace("\n", " "),
            )
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
