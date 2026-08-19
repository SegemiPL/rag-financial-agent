"""Structure-aware chunking for financial Markdown documents."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""
    source_file: str = ""
    page_range: tuple[int, int] = (0, 0)
    section_title: str = "unknown"
    chunk_type: str = "text"


class FinanceChunker:
    def __init__(self, max_tokens: int = 1024, overlap_tokens: int = 128):
        if max_tokens <= 0 or not 0 <= overlap_tokens < max_tokens:
            raise ValueError("Require max_tokens > overlap_tokens >= 0")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 2)

    @staticmethod
    def _stable_id(source: str, kind: str, text: str) -> str:
        digest = hashlib.sha256(f"{source}\0{kind}\0{text}".encode()).hexdigest()[:20]
        return f"{Path(source).name}:{kind}:{digest}"

    def parse_mineru_output(self, md_path: str | Path) -> list[Chunk]:
        path = Path(md_path).expanduser().resolve()
        content = path.read_text(encoding="utf-8")
        chunks: list[Chunk] = []
        heading = "unknown"
        paragraphs: list[str] = []
        paragraph_tokens = 0

        def flush() -> None:
            nonlocal paragraphs, paragraph_tokens
            if not paragraphs:
                return
            text = "\n\n".join(paragraphs)
            chunks.append(self._make_chunk(path, heading, "text", text))
            kept: list[str] = []
            kept_tokens = 0
            for paragraph in reversed(paragraphs):
                size = self._estimate_tokens(paragraph)
                if kept and kept_tokens + size > self.overlap_tokens:
                    break
                if size > self.overlap_tokens and kept_tokens == 0:
                    break
                kept.insert(0, paragraph)
                kept_tokens += size
            paragraphs, paragraph_tokens = kept, kept_tokens

        table_lines: list[str] = []
        for raw_line in content.splitlines():
            line = raw_line.rstrip()
            if re.match(r"^#{1,3}\s+", line):
                flush()
                heading = re.sub(r"^#{1,3}\s+", "", line).strip()
                continue
            if line.strip().startswith("|") and line.strip().endswith("|"):
                flush()
                table_lines.append(line)
                continue
            if table_lines:
                table = "\n".join(table_lines)
                if len(table_lines) >= 2:
                    chunks.append(self._make_chunk(path, heading, "table", table))
                table_lines = []
            if not line.strip():
                continue
            size = self._estimate_tokens(line)
            if paragraphs and paragraph_tokens + size > self.max_tokens:
                flush()
            paragraphs.append(line.strip())
            paragraph_tokens += size

        if table_lines and len(table_lines) >= 2:
            chunks.append(self._make_chunk(path, heading, "table", "\n".join(table_lines)))
        flush()
        return chunks

    def _make_chunk(self, path: Path, section: str, kind: str, text: str) -> Chunk:
        metadata = {"section": section, "char_count": len(text)}
        if kind == "table":
            first_line = text.splitlines()[0]
            metadata["table_headers"] = [
                cell.strip() for cell in first_line.split("|") if cell.strip()
            ]
        return Chunk(
            text=text,
            metadata=metadata,
            chunk_id=self._stable_id(str(path), kind, text),
            source_file=str(path),
            section_title=section,
            chunk_type=kind,
        )
