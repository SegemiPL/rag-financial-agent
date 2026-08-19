"""Rule-based checks for unsupported numbers, dates, and policy terms."""

import re
from typing import Any


class HallucinationGuard:
    def check(self, answer: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
        source_text = "\n".join(source.get("text", "") for source in sources)
        issues = []
        for number in set(re.findall(r"\d+(?:\.\d+)?%?", answer)):
            if len(number) > 2 and number not in source_text:
                issues.append(
                    {"type": "unverified_number", "content": number, "severity": "warning"}
                )
        for date in set(re.findall(r"20\d{2}年\d{1,2}月(?:\d{1,2}日)?", answer)):
            if date not in source_text:
                issues.append({"type": "unverified_date", "content": date, "severity": "warning"})
        for keyword in ("降准", "降息", "MLF", "LPR", "注册制", "资管新规"):
            if keyword in answer and keyword not in source_text:
                issues.append({"type": "unverified_policy", "content": keyword, "severity": "high"})
        score = min(1.0, sum(0.3 if issue["severity"] == "high" else 0.1 for issue in issues))
        return {"is_clean": not issues, "issues": issues, "risk_score": score}
