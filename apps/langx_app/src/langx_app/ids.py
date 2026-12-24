from __future__ import annotations

import uuid


def point_id_for_chunk(chunk_id: str) -> str:
    # Keep the persisted UUID namespace stable across the app/package rename.
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"langchain-attractions:{chunk_id}",
        )
    )
