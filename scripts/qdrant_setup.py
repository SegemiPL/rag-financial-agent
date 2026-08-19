"""Create or validate the financial-policy Qdrant collection."""

from qdrant_client import QdrantClient, models
from settings import settings


def setup_collection() -> None:
    client = QdrantClient(url=settings.qdrant_url)
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=settings.embedding_dimension,
                distance=models.Distance.COSINE,
                on_disk=True,
            ),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, full_scan_threshold=10_000),
            optimizers_config=models.OptimizersConfigDiff(
                default_segment_number=2, indexing_threshold=5_000
            ),
        )
    keyword = models.PayloadSchemaType.KEYWORD
    for field in ("doc_type", "report_date", "institution", "tickers", "policy_keywords"):
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name=field,
            field_schema=keyword,
            wait=True,
        )
    print(f"Qdrant collection ready: {settings.qdrant_collection}")


if __name__ == "__main__":
    setup_collection()
