"""Safe wrapper around llama.cpp's embedding executable."""

import json
import subprocess
import tempfile
from pathlib import Path


class LocalEmbeddingService:
    def __init__(self, model_path: str | Path, llama_cpp_path: str = "llama-embedding"):
        self.model_path = Path(model_path).expanduser().resolve()
        self.llama_cpp_path = llama_cpp_path

    def encode(self, texts: list[str], batch_size: int = 4) -> list[list[float]]:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Embedding model not found: {self.model_path}")
        embeddings: list[list[float]] = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            with tempfile.TemporaryDirectory(prefix="financial-rag-") as directory:
                input_path = Path(directory) / "input.txt"
                output_path = Path(directory) / "output.json"
                input_path.write_text(
                    "\n".join(text.replace("\n", " ") for text in batch), encoding="utf-8"
                )
                subprocess.run(
                    [
                        self.llama_cpp_path,
                        "-m",
                        str(self.model_path),
                        "-f",
                        str(input_path),
                        "--pooling",
                        "mean",
                        "-ngl",
                        "999",
                        "--embd-normalize",
                        "2",
                        "-o",
                        str(output_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                data = json.loads(output_path.read_text(encoding="utf-8"))
                if len(data) != len(batch):
                    raise RuntimeError(f"Expected {len(batch)} embeddings, received {len(data)}")
                embeddings.extend(data)
        return embeddings
