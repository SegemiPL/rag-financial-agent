from chunker_finance import FinanceChunker


def test_chunker_preserves_section_and_table(tmp_path):
    document = tmp_path / "report.md"
    document.write_text(
        "# 政策摘要\n\n中国人民银行发布货币政策报告，说明流动性安排。\n\n"
        "| 指标 | 数值 |\n|---|---|\n| LPR | 3.1% |\n\n## 影响\n\n银行净息差可能承压。",
        encoding="utf-8",
    )
    chunks = FinanceChunker(max_tokens=50, overlap_tokens=5).parse_mineru_output(document)
    assert any(chunk.chunk_type == "table" for chunk in chunks)
    assert {chunk.section_title for chunk in chunks} >= {"政策摘要", "影响"}
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_chunk_ids_are_deterministic(tmp_path):
    document = tmp_path / "report.md"
    document.write_text("# 标题\n\n这是一段足够长的金融政策分析内容。", encoding="utf-8")
    chunker = FinanceChunker()
    assert [c.chunk_id for c in chunker.parse_mineru_output(document)] == [
        c.chunk_id for c in chunker.parse_mineru_output(document)
    ]
