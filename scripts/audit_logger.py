"""Append-only JSON audit records for RAG requests."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


class AuditLogger:
    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir).expanduser().resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, query: str, sources: list[dict], answer: str, model: str) -> Path:
        now = datetime.now(UTC)
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        entry = {
            "timestamp": now.isoformat(),
            "query_hash": query_hash,
            "query": query,
            "model": model,
            "sources": [source.get("chunk_id", "") for source in sources],
            "answer_hash": hashlib.sha256(answer.encode()).hexdigest()[:16],
            "answer_length": len(answer),
        }
        path = self.log_dir / f"{now.strftime('%Y%m%dT%H%M%S.%fZ')}_{query_hash}.json"
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
