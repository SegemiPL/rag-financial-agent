#!/usr/bin/env bash
set -euo pipefail

input_dir="${1:-documents}"
output_dir="${2:-parsed}"
mkdir -p "$output_dir"
find "$input_dir" -type f \( -iname '*.pdf' -o -iname '*.docx' -o -iname '*.xlsx' -o -iname '*.html' \) -print0 |
while IFS= read -r -d '' file; do
  filename="$(basename "$file")"
  echo "[$(date +%H:%M:%S)] Parsing: $filename"
  mineru -p "$file" -o "$output_dir/${filename%.*}" --mode precision
done

