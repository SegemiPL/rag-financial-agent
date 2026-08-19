"""Sequential, resumable RTX 5090 model-quality validation with llama.cpp."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "validation/models_5090.json"
DEFAULT_DATASET = ROOT / "validation/finance_test_50.json"
DEFAULT_OUTPUT = ROOT / "validation_results/5090"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def capture_command(command: list[str]) -> str:
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "unavailable"


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: int = 600) -> None:
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            response = httpx.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                return
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"llama-server did not become healthy: {last_error}")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def call_model(endpoint: str, test: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    response = httpx.post(
        endpoint,
        json={
            "model": model["id"],
            "messages": [
                {"role": "system", "content": test.get("system", "你是严谨的金融研究助理。")},
                {"role": "user", "content": test["prompt"]},
            ],
            "temperature": model.get("temperature", 0.15),
            "top_p": model.get("top_p", 0.85),
            "seed": model.get("seed", 42),
            "max_tokens": test.get("max_tokens", 1536),
            "chat_template_kwargs": {"enable_thinking": model.get("enable_thinking", False)},
        },
        timeout=model.get("request_timeout_seconds", 900),
    )
    response.raise_for_status()
    elapsed = time.monotonic() - started
    data = response.json()
    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens") or max(1, int(len(answer) * 0.6))
    return {
        "answer": answer,
        "elapsed_seconds": round(elapsed, 3),
        "speed_tok_s": round(completion_tokens / elapsed, 3),
        "usage": usage,
        "finish_reason": data["choices"][0].get("finish_reason"),
    }


def read_completed(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "error" not in row:
                completed.add((row["test_id"], row["trial"]))
    return completed


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def server_command(
    binary: str, model: dict[str, Any], port: int, model_dir: Path | None = None
) -> list[str]:
    if model_dir is not None:
        model_path = model_dir.expanduser().resolve() / model["gguf_file"]
        if not model_path.is_file():
            raise FileNotFoundError(f"Local GGUF not found: {model_path}")
        model_source = ["--model", str(model_path)]
    else:
        model_source = ["-hf", model["hf_model"]]
    command = [
        binary,
        *model_source,
        "--alias",
        model["id"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "999",
        "--ctx-size",
        str(model.get("context_size", 8192)),
        "--parallel",
        "1",
        "--metrics",
        "--reasoning",
        "on" if model.get("enable_thinking", False) else "off",
    ]
    command.extend(model.get("server_args", []))
    return command


def run_model(
    model: dict[str, Any],
    tests: list[dict[str, Any]],
    binary: str,
    output_dir: Path,
    port: int,
    trials: int,
    model_dir: Path | None,
) -> None:
    result_path = output_dir / f"{model['id']}.jsonl"
    log_path = output_dir / f"{model['id']}.server.log"
    completed = read_completed(result_path)
    pending = [
        (test, trial)
        for test in tests
        for trial in range(1, trials + 1)
        if (test["id"], trial) not in completed
    ]
    if not pending:
        print(f"[{model['id']}] already complete")
        return

    command = server_command(binary, model, port, model_dir)
    print(f"[{model['id']}] starting: {' '.join(command)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as server_log:
        process = subprocess.Popen(
            command,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            wait_for_server(base_url, process)
            endpoint = f"{base_url}/v1/chat/completions"
            for index, (test, trial) in enumerate(pending, 1):
                print(
                    f"[{model['id']}] {index}/{len(pending)} {test['id']} trial={trial}",
                    flush=True,
                )
                row = {
                    "model_id": model["id"],
                    "test_id": test["id"],
                    "category": test["category"],
                    "trial": trial,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
                try:
                    row.update(call_model(endpoint, test, model))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                append_jsonl(result_path, row)
        finally:
            stop_server(process)


def run(args: argparse.Namespace) -> None:
    config = load_json(args.config)
    dataset = load_json(args.dataset)
    tests = dataset["tests"]
    if args.test_ids:
        selected_tests = set(args.test_ids)
        tests = [test for test in tests if test["id"] in selected_tests]
        unknown_tests = selected_tests - {test["id"] for test in tests}
        if unknown_tests:
            raise SystemExit(f"Unknown test ids: {', '.join(sorted(unknown_tests))}")
    if args.limit is not None:
        tests = tests[: args.limit]
    selected = set(args.models or [])
    models = [model for model in config["models"] if not selected or model["id"] in selected]
    unknown = selected - {model["id"] for model in models}
    if unknown:
        raise SystemExit(f"Unknown model ids: {', '.join(sorted(unknown))}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "started_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "dataset_version": dataset.get("version"),
        "trials": args.trials,
        "models": [model["id"] for model in models],
        "nvidia_smi": capture_command(["nvidia-smi"]),
        "llama_server_version": capture_command([args.llama_server, "--version"]),
    }
    (args.output / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for model in models:
        run_model(
            model,
            tests,
            args.llama_server,
            args.output,
            args.port,
            args.trials,
            args.model_dir,
        )


def check(args: argparse.Namespace) -> None:
    config = load_json(args.config)
    dataset = load_json(args.dataset)
    ids = [test["id"] for test in dataset["tests"]]
    if len(ids) != 50 or len(ids) != len(set(ids)):
        raise SystemExit("Dataset must contain 50 uniquely identified tests")
    model_ids = [model["id"] for model in config["models"]]
    if len(model_ids) != len(set(model_ids)):
        raise SystemExit("Model ids must be unique")
    print(f"Configuration valid: {len(model_ids)} models, {len(ids)} tests")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "run"), nargs="?", default="check")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--test-ids", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--trials", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        namespace = parse_args()
        (check if namespace.command == "check" else run)(namespace)
    except KeyboardInterrupt:
        print("Interrupted; completed results remain resumable.", file=sys.stderr)
        raise SystemExit(130) from None
