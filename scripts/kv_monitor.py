"""Memory-pressure-based context recommendations."""

from typing import Any

import psutil


class KVCacheManager:
    def check(self) -> dict[str, Any]:
        memory = psutil.virtual_memory()
        return {
            "total_gb": round(memory.total / 1024**3, 1),
            "available_gb": round(memory.available / 1024**3, 1),
            "percent": memory.percent,
            "is_critical": memory.percent > 85,
            "action": "reduce_context" if memory.percent > 85 else "normal",
        }

    def recommend_context(self, model_size_gb: float) -> int:
        available = psutil.virtual_memory().available / 1024**3
        remaining = available - 8 - model_size_gb
        safe = int((remaining / 0.3) * 1024)
        return max(4096, min(safe, 32768))
