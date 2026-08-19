#!/usr/bin/env bash
set -u

echo "=== Service Status ==="
python3 -c 'import psutil; m=psutil.virtual_memory(); print(f"Memory: {m.percent}% used, {m.available/1024**3:.1f} GB available")' 2>/dev/null || echo "Memory: psutil unavailable"
echo "[Ollama]"
curl --silent --fail http://localhost:11434/api/tags 2>/dev/null | python3 -c 'import json,sys; print("\n".join(m["name"] for m in json.load(sys.stdin).get("models", [])) or "  no models")' || echo "  OFFLINE"
echo "[Qdrant]"
curl --silent --fail http://localhost:6333/healthz 2>/dev/null || echo "  OFFLINE"

