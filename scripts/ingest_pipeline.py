"""Batch ingestion of MinerU Markdown into Qdrant."""

import argparse
import hashlib
from pathlib import Path

from chunker_finance import FinanceChunker
from embedding_service import LocalEmbeddingService
from metadata_extractor import FinancialMetadataExtractor
from qdrant_client import QdrantClient, models
from settings import settings


class FinancialDocumentIngestion:
    def __init__(self) -> None:
        self.client = QdrantClient(url=settings.qdrant_url)
        self.embedder = LocalEmbeddingService(
            settings.embedding_model_path, settings.llama_embedding_bin
        )
        self.chunker = FinanceChunker(max_tokens=1024, overlap_tokens=128)
        self.extractor = FinancialMetadataExtractor()

    @staticmethod
    def _point_id(chunk_id: str) -> int:
        return int.from_bytes(hashlib.sha256(chunk_id.encode()).digest()[:8], "big") & (
            (1 << 63) - 1
        )

    def ingest_file(self, md_path: str | Path) -> int:
        path = Path(md_path).expanduser().resolve()
        content = path.read_text(encoding="utf-8")
        chunks = self.chunker.parse_mineru_output(path)
        if not chunks:
            return 0
        embeddings = self.embedder.encode([chunk.text for chunk in chunks])
        base_metadata = self.extractor.extract(path, content)
        points = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            payload = {
                **base_metadata,
                **chunk.metadata,
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
                "section_title": chunk.section_title,
                "chunk_type": chunk.chunk_type,
            }
            points.append(
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id), vector=embedding, payload=payload
                )
            )
        self.client.upsert(settings.qdrant_collection, points=points, wait=True)
        print(f"Ingested {len(points)} chunks from {path}")
        return len(points)

    def batch_ingest(self, parsed_dir: str | Path) -> int:
        paths = sorted(Path(parsed_dir).expanduser().resolve().glob("**/*.md"))
        total = sum(self.ingest_file(path) for path in paths)
        print(f"Total ingested: {total} chunks from {len(paths)} Markdown files")
        return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parsed_dir", nargs="?", default="parsed")
    args = parser.parse_args()
    FinancialDocumentIngestion().batch_ingest(args.parsed_dir)
