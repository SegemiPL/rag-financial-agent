"""Generate a blinded human-scoring workbook (CSV) and aggregate completed ratings."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def blind_id(model_id: str, salt: str) -> str:
    return "model-" + hashlib.sha256(f"{salt}:{model_id}".encode()).hexdigest()[:8]


def prepare(results_dir: Path, dataset_path: Path, output: Path, salt: str) -> None:
    tests = {
        row["id"]: row for row in json.loads(dataset_path.read_text(encoding="utf-8"))["tests"]
    }
    rows = []
    for path in sorted(results_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            if result.get("error"):
                continue
            test = tests[result["test_id"]]
            rows.append(
                {
                    "blind_model": blind_id(result["model_id"], salt),
                    "test_id": result["test_id"],
                    "category": result["category"],
                    "trial": result["trial"],
                    "prompt": test["prompt"],
                    "rubric": " | ".join(test["rubric"]),
                    "answer": result["answer"],
                    "accuracy_1_5": "",
                    "completeness_1_5": "",
                    "grounding_1_5": "",
                    "clarity_1_5": "",
                    "hallucination_0_or_1": "",
                    "reviewer_notes": "",
                }
            )
    rows.sort(key=lambda row: (row["test_id"], row["blind_model"], row["trial"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    mapping = {blind_id(path.stem, salt): path.stem for path in sorted(results_dir.glob("*.jsonl"))}
    output.with_suffix(".mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(rows)} blinded answers: {output}")


def summarize(scored_csv: Path, mapping_path: Path, output: Path) -> None:
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    scores = defaultdict(list)
    hallucinations = defaultdict(list)
    with scored_csv.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            fields = ["accuracy_1_5", "completeness_1_5", "grounding_1_5", "clarity_1_5"]
            if not all(row[field].strip() for field in fields):
                continue
            model = mapping[row["blind_model"]]
            scores[model].append(statistics.mean(float(row[field]) for field in fields))
            if row["hallucination_0_or_1"].strip():
                hallucinations[model].append(float(row["hallucination_0_or_1"]))
    summary = []
    for model, values in scores.items():
        summary.append(
            {
                "model": model,
                "answers_scored": len(values),
                "mean_quality_5": round(statistics.mean(values), 3),
                "hallucination_rate": round(statistics.mean(hallucinations[model]), 3)
                if hallucinations[model]
                else None,
            }
        )
    summary.sort(key=lambda row: row["mean_quality_5"], reverse=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "validation_results/5090")
    parser.add_argument("--dataset", type=Path, default=ROOT / "validation/finance_test_50.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "validation_results/5090/human_scoring.csv"
    )
    parser.add_argument("--salt", default="financial-rag-v1")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    mapping = args.output.with_suffix(".mapping.json")
    if args.summarize:
        summarize(args.output, mapping, args.output.with_name("quality_summary.json"))
    else:
        prepare(args.results, args.dataset, args.output, args.salt)


if __name__ == "__main__":
    main()
