from metadata_extractor import FinancialMetadataExtractor


def test_metadata_extraction(tmp_path):
    path = tmp_path / "2026Q1_行业研究.md"
    content = "中国人民银行发布货币政策报告，涉及LPR。股票代码 600000。"
    metadata = FinancialMetadataExtractor().extract(path, content)
    assert metadata["doc_type"] == "monetary_policy"
    assert metadata["institution"] == "中国人民银行"
    assert metadata["report_date"] == "2026-Q1"
    assert metadata["tickers"] == ["600000"]
    assert "货币政策" in metadata["policy_keywords"]
