"""End-to-end local financial RAG command-line application."""

import argparse
from typing import Any

import httpx
from audit_logger import AuditLogger
from hallucination_guard import HallucinationGuard
from retrieval_engine import FinancialRetrievalEngine
from settings import settings


class FinancialRAGPipeline:
    def __init__(self) -> None:
        self.retrieval = FinancialRetrievalEngine()
        self.guard = HallucinationGuard()
        self.audit = AuditLogger(settings.audit_dir)

    def query(self, user_query: str, **filters: Any) -> dict[str, Any]:
        results = self.retrieval.search(user_query, **filters)
        if not results:
            return {
                "query": user_query,
                "answer": "知识库中没有找到相关文档。",
                "sources": [],
                "confidence": 0.0,
            }
        context = "\n\n".join(
            f"[Source: {index}] {item['metadata'].get('source_file', 'unknown')} | "
            f"{item['metadata'].get('section_title', '')}\n{item['text'][:3000]}"
            for index, item in enumerate(results, 1)
        )
        response = httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/v1/chat/completions",
            json={
                "model": settings.ollama_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是金融政策分析师。所有事实必须引用 [Source: N]。",
                    },
                    {"role": "user", "content": f"参考资料：\n{context}\n\n问题：{user_query}"},
                ],
                "temperature": 0.15,
                "max_tokens": 4096,
            },
            timeout=300,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        guard = self.guard.check(answer, results)
        audit_path = self.audit.log(user_query, results, answer, settings.ollama_model)
        return {
            "query": user_query,
            "answer": answer,
            "sources": [
                {
                    "ref_id": index,
                    "chunk_id": item["chunk_id"],
                    "score": item["score"],
                    **item["metadata"],
                }
                for index, item in enumerate(results, 1)
            ],
            "guard": guard,
            "confidence": max(0.0, 1.0 - guard["risk_score"]),
            "audit_path": str(audit_path),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--doc-type")
    parser.add_argument("--institution")
    args = parser.parse_args()
    result = FinancialRAGPipeline().query(
        args.query, doc_type=args.doc_type, institution=args.institution
    )
    print(result["answer"])
    print(f"\n幻觉检查: {result['guard']}")
