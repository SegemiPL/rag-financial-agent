#!/usr/bin/env bash
set -u

echo "=== $(date) Daily Check ==="
bash "$(dirname "$0")/check_services.sh"
echo "[Collection]"
curl --silent --fail http://localhost:6333/collections/financial_policies 2>/dev/null | python3 -c 'import json,sys; print("points:", json.load(sys.stdin).get("result", {}).get("points_count", "unknown"))' || echo "  unavailable"
df -h . | tail -1 | awk '{print "Disk available: " $4}'

