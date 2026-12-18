from pathlib import Path

from rag.ingestion import load_knowledge_base, split_documents

documents = load_knowledge_base(Path("."))
chunks = split_documents(documents)

assert len(documents) == 12
assert len({doc.metadata["doc_id"] for doc in documents}) == 12
assert all(chunk.metadata["token_count"] <= 300 for chunk in chunks)

print(f"documents={len(documents)}, chunks={len(chunks)}")
