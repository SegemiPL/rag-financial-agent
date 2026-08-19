"""Dense retrieval with optional metadata filters."""

from typing import Any

from embedding_service import LocalEmbeddingService
from qdrant_client import QdrantClient, models
from settings import settings


class FinancialRetrievalEngine:
    def __init__(self) -> None:
        self.client = QdrantClient(url=settings.qdrant_url)
        self.embedder = LocalEmbeddingService(
            settings.embedding_model_path, settings.llama_embedding_bin
        )

    def search(
        self,
        query: str,
        doc_type: str | None = None,
        institution: str | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        conditions = []
        for key, value in (("doc_type", doc_type), ("institution", institution)):
            if value:
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                )
        query_filter = models.Filter(must=conditions) if conditions else None
        vector = self.embedder.encode([query])[0]
        response = self.client.query_points(
            collection_name=settings.qdrant_collection,
            query=vector,
            query_filter=query_filter,
            limit=top_k or settings.rag_top_k,
            with_payload=True,
        )
        return [
            {
                "text": (point.payload or {}).get("text", ""),
                "metadata": point.payload or {},
                "chunk_id": (point.payload or {}).get("chunk_id", ""),
                "score": point.score,
            }
            for point in response.points
        ]
