from hallucination_guard import HallucinationGuard


def test_guard_flags_unsupported_policy_and_number():
    result = HallucinationGuard().check("2026年8月降准0.5%", [{"text": "政策保持稳定"}])
    assert not result["is_clean"]
    assert {issue["type"] for issue in result["issues"]} >= {
        "unverified_policy",
        "unverified_number",
    }


def test_guard_accepts_supported_content():
    source = {"text": "2026年8月降准0.5%"}
    assert HallucinationGuard().check(source["text"], [source])["is_clean"]
