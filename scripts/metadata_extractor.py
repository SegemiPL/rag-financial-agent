"""Metadata extraction for Chinese financial documents."""

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class FinancialMetadataExtractor:
    DOC_PATTERNS = {
        "monetary_policy": r"货币政策|央行|MLF|LPR|降准|降息",
        "regulatory_notice": r"监管|证监会|金融监管总局|银保监会|公告|通知",
        "industry_report": r"行业研究|深度报告|行业分析",
        "company_report": r"公司研究|个股|首次覆盖",
        "financial_statement": r"年报|季报|半年报|审计报告",
        "macro_report": r"宏观|经济|GDP|CPI|PMI",
    }
    INSTITUTIONS = (
        "中国人民银行",
        "国家金融监督管理总局",
        "中国证监会",
        "中信证券",
        "中金公司",
        "华泰证券",
        "国泰君安",
        "海通证券",
        "招商证券",
        "申万宏源",
        "广发证券",
    )
    POLICY_KEYWORDS = (
        "货币政策",
        "财政政策",
        "金融监管",
        "资本市场改革",
        "注册制",
        "利率市场化",
        "汇率形成机制",
        "房地产金融",
        "绿色金融",
        "普惠金融",
        "数字人民币",
        "跨境资本流动",
        "系统性风险",
    )

    def extract(self, filepath: str | Path, content: str) -> dict[str, Any]:
        path = Path(filepath).expanduser().resolve()
        probe = f"{path.name}\n{content[:5000]}"
        return {
            "source_file": str(path),
            "doc_type": next(
                (kind for kind, pattern in self.DOC_PATTERNS.items() if re.search(pattern, probe)),
                "general",
            ),
            "institution": next(
                (institution for institution in self.INSTITUTIONS if institution in content[:3000]),
                "unknown",
            ),
            "report_date": self._extract_date(path.name, content),
            "tickers": sorted(set(re.findall(r"\b(?:600|000|001|002|300|688)\d{3}\b", content)))[
                :20
            ],
            "policy_keywords": [word for word in self.POLICY_KEYWORDS if word in content],
            "imported_at": datetime.now(UTC).isoformat(),
            "version": "1.0",
        }

    @staticmethod
    def _extract_date(filename: str, content: str) -> str | None:
        for source in (filename, content[:1000]):
            match = re.search(r"(20\d{2})[-年/.]?(\d{1,2})[-月/.]?(\d{1,2})日?", source)
            if match:
                year, month, day = map(int, match.groups())
                try:
                    return datetime(year, month, day).date().isoformat()
                except ValueError:
                    pass
            quarter = re.search(r"(20\d{2})Q([1-4])", source, re.IGNORECASE)
            if quarter:
                return f"{quarter.group(1)}-Q{quarter.group(2)}"
            month_only = re.search(r"(20\d{2})年(\d{1,2})月", source)
            if month_only:
                return f"{int(month_only.group(1)):04d}-{int(month_only.group(2)):02d}"
        return None
