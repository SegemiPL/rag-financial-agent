# 金融投资政策本地 LLM 部署方案（Mac Mini 64GB 专版）
# Financial Policy Local LLM Deployment Guide (Mac Mini 64GB Edition)

> **版本**: v2.0  
> **更新日期**: 2026-08-17  
> **核心约束**: RTX 5090 32GB 仅用于前期模型验证，最终生产环境仅限 Mac Mini 64GB Unified Memory  
> **适用场景**: 个人/小团队金融投资政策研究辅助，日均 100-200 次查询

---

## 目录

1. [总体架构与约束说明](#一总体架构与约束说明)
2. [5090 验证阶段（Week 1-2）](#二5090-验证阶段week-1-2)
3. [Mac Mini 生产部署（Week 3+）](#三mac-mini-生产部署week-3)
4. [RAG 系统完整部署](#四rag-系统完整部署)
5. [模型选型与量化策略](#五模型选型与量化策略)
6. [金融业务测试集](#六金融业务测试集)
7. [幻觉检测与合规](#七幻觉检测与合规)
8. [性能监控与运维](#八性能监控与运维)
9. [附录：全部代码文件](#九附录全部代码文件)

---

## 一、总体架构与约束说明

### 1.1 硬件约束矩阵

| 硬件 | 角色 | 内存/显存 | 使用期限 | 关键限制 |
|------|------|-----------|----------|----------|
| **RTX 5090 32GB** | **前期验证** | 32GB GDDR7 | Week 1-2 仅 | 无法验证 70B；无法验证 Mac 实际体验 |
| **Mac Mini 64GB** | **唯一生产环境** | 64GB Unified Memory | 长期 7x24 | 无 FP8/FP4 硬件加速；内存带宽 273 GB/s (M4 Pro) |

### 1.2 5090 验证的核心价值与边界

**5090 能验证的**：
- 同量化（Q4_K_M）下，14B/27B/35B-A3B 哪个模型金融质量最好
- 同一模型的 Q4/Q6/Q8 输出差异（量化损失评估）
- 长上下文（32K/64K/128K）稳定性
- 金融幻觉基线（数字/日期/政策引用准确率）

**5090 不能验证的（必须在 Mac 上测）**：
- 实际生成速度（tok/s）与交互体验
- 内存压力与 swap 触发阈值
- 多模型常驻 + 系统并发的稳定性
- 7x24 运行的散热与可靠性

### 1.3 Mac Mini 64GB 统一内存分配（生产常驻）

```
Mac Mini 64GB Unified Memory
|
|-- macOS + 浏览器 + Office:  ~8 GB
|-- Qdrant 向量数据库:         ~3 GB  (10万+ chunks, on-disk payload)
|-- Embedding 1.5B (常驻):      ~2 GB  (Qwen3-Embedding-1.5B Q4)
|-- Rerank 4B (常驻):         ~5 GB  (Qwen3-Reranker-4B Q4)
|-- 生成模型 27B Q6_K (常驻):  ~22 GB (Qwen3.8-27B 主力)
|-- KV Cache (32K context):    ~4 GB  (动态)
|-- 余量/缓冲:                 ~20 GB (临时加载 14B / 大文件处理)
|
Total Active: ~44 GB / 64 GB (余量 20GB，安全)
```

---

## 二、5090 验证阶段（Week 1-2）

### 2.1 验证目标与产出清单

| 验证项 | 方法 | 5090 配置 | 产出文件 | 验收标准 |
|--------|------|-----------|----------|----------|
| 模型质量排序 | 50 题金融测试集，3 模型并行 | Q4_K_M 统一量化 | `model_quality_rank.md` | 人工评分 > 4.0/5.0 |
| 量化损失评估 | 27B 跑 Q4/Q6/Q8 对比 | llama.cpp GGUF | `quantization_gap_report.md` | Q6 vs Q8 差异 < 5% |
| 长上下文稳定性 | 逐步加压 32K->64K->128K | 单流测试 | `context_limit_map.json` | 目标模型 64K 不 OOM |
| 幻觉基线 | 数字/日期/政策引用测试集 | 同模型跑 3 次 | `hallucination_baseline.json` | 幻觉率 < 10% |
| 速度基准 | 同 prompt 记录 tok/s | vLLM/llama.cpp | `speed_benchmark_5090.json` | 仅作 Mac 估算参考 |

### 2.2 5090 上必须对齐的验证条件

**关键原则**：5090 上验证时必须使用和 Mac 最终环境**完全相同的量化格式和框架**。

```bash
# 5090 上验证用 llama.cpp + GGUF（与 Mac 对齐）
# 不要用 vLLM FP16/FP8，因为 Mac 跑不了

# 候选模型下载（GGUF 格式）
wget https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-Q4_K_M.gguf
wget https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-Q6_K.gguf
wget https://huggingface.co/bartowski/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-Q4_K_M.gguf
wget https://huggingface.co/bartowski/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf

# 启动验证服务（llama.cpp server，CUDA 后端）
./llama-server -m Qwen3.8-27B-Q4_K_M.gguf -ngl 999 --host 0.0.0.0 --port 8080
./llama-server -m Qwen3.8-27B-Q6_K.gguf -ngl 999 --host 0.0.0.0 --port 8081
./llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf -ngl 999 --host 0.0.0.0 --port 8082
./llama-server -m Qwen3-14B-Q4_K_M.gguf -ngl 999 --host 0.0.0.0 --port 8083
```

### 2.3 5090 验证脚本

```python
#!/usr/bin/env python3
# validate_5090.py
# 在 5090 服务器上运行，生成验证报告

import requests
import json
import time
import statistics
from pathlib import Path

MODELS = {
    "27B-Q4": "http://localhost:8080/v1/chat/completions",
    "27B-Q6": "http://localhost:8081/v1/chat/completions",
    "35B-A3B-Q4": "http://localhost:8082/v1/chat/completions",
    "14B-Q4": "http://localhost:8083/v1/chat/completions",
}

TEST_PROMPTS = [
    {
        "id": "PI-01",
        "category": "policy_interpretation",
        "prompt": "2026年8月央行维持逆回购利率1.7%不变，请解读操作规模信号意义、对10年期国债收益率的传导路径、与MLF利率利差变化含义。",
        "evaluation": ["政策意图准确性", "传导机制完整性", "数据引用正确性"],
    },
    {
        "id": "NR-03",
        "category": "numerical_reasoning",
        "prompt": "某银行2025年净利润500亿，ROE 12%，2026年净利润增长15%但股本增加20%，计算2026年ROE。逐步推理。",
        "evaluation": ["计算准确性", "步骤完整性", "金融概念正确性"],
    },
    {
        "id": "DE-02",
        "category": "document_extraction",
        "prompt": "[插入5000字监管文件] 请提取所有涉及系统重要性银行附加监管要求的条款，整理为：条款编号|要求内容|生效日期|适用范围|违规处罚。",
        "evaluation": ["提取完整性", "格式规范性", "无幻觉"],
    },
    {
        "id": "MD-01",
        "category": "multi_doc_comparison",
        "prompt": "以下是2024和2025年同一银行年报风险管理章节摘要。请对比：信用风险计量方法变化、市场风险VaR参数调整、操作风险损失事件数量趋势。输出差异表格。",
        "evaluation": ["对比维度完整性", "事实准确性", "表格清晰度"],
    },
    {
        "id": "CC-04",
        "category": "compliance_check",
        "prompt": "某理财产品说明书声称本金100%保障，预期年化收益5.8%。请根据资管新规和理财销售管理办法，逐条指出合规风险点。",
        "evaluation": ["法规引用准确性", "风险点覆盖度", "整改建议可行性"],
    },
]


def call_model(endpoint, prompt, max_tokens=2048):
    start = time.time()
    r = requests.post(
        endpoint,
        json={
            "model": "local",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        },
    )
    elapsed = time.time() - start
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    # 估算 token 数
    est_tokens = len(text) * 0.6  # 中文字符估算
    speed = est_tokens / elapsed if elapsed > 0 else 0
    return {
        "text": text,
        "elapsed": elapsed,
        "speed_tok_s": speed,
        "prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0),
        "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
    }


def run_validation():
    results = {}
    for model_name, endpoint in MODELS.items():
        print(f"\n{'=' * 60}")
        print(f"Validating: {model_name}")
        print(f"{'=' * 60}")
        model_results = []
        for test in TEST_PROMPTS:
            print(f"  [{test['id']}] {test['category']} ... ", end="", flush=True)
            try:
                result = call_model(endpoint, test["prompt"])
                model_results.append(
                    {"test_id": test["id"], "category": test["category"], **result}
                )
                print(f"OK ({result['speed_tok_s']:.1f} tok/s)")
            except Exception as e:
                print(f"FAIL: {e}")
                model_results.append({"test_id": test["id"], "error": str(e)})

        # 统计
        speeds = [r["speed_tok_s"] for r in model_results if "speed_tok_s" in r]
        results[model_name] = {
            "raw": model_results,
            "avg_speed": statistics.mean(speeds) if speeds else 0,
            "std_speed": statistics.stdev(speeds) if len(speeds) > 1 else 0,
            "success_rate": sum(1 for r in model_results if "error" not in r) / len(model_results),
        }

    # 保存结果
    Path("validation_results").mkdir(exist_ok=True)
    with open("validation_results/5090_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print("VALIDATION SUMMARY")
    print(f"{'=' * 60}")
    for model, data in results.items():
        print(
            f"{model:15s} | Avg Speed: {data['avg_speed']:6.1f} tok/s | Success: {data['success_rate'] * 100:.0f}%"
        )

    return results


if __name__ == "__main__":
    run_validation()
```

### 2.4 5090 验证结束后迁移到 Mac 的文件清单

```bash
# 5090 上打包
mkdir -p ~/mac_migration
cp validation_results/5090_benchmark.json ~/mac_migration/
cp validation_results/model_quality_rank.md ~/mac_migration/
cp validation_results/quantization_gap_report.md ~/mac_migration/
cp validation_results/hallucination_baseline.json ~/mac_migration/
cp finance_test_50.json ~/mac_migration/  # 测试集，Mac 上复测用

# 传输到 Mac（U盘/网盘/内网）
rsync -avz ~/mac_migration/ mac-mini:~/validation_results/
```

---

## 三、Mac Mini 生产部署（Week 3+）

### 3.1 环境准备

```bash
# 1. 确认硬件型号（内存带宽至关重要）
system_profiler SPHardwareDataType | grep "Memory"
# M4 Pro: 273 GB/s | M4 Max: 400 GB/s | M4 基础: 120 GB/s

# 2. 安装基础工具
brew install ollama qdrant docker
pip install qdrant-client psutil

# 3. 创建工作目录
mkdir -p ~/finance-llm/{models,documents,parsed,scripts,logs,audit}
```

### 3.2 Ollama 模型管理

```bash
# 拉取主力模型（根据 5090 验证结果选择其一）
# 推荐：Qwen3.8-27B Q6_K（质量最优，64GB 充裕）
ollama pull qwen3.8:27b-q6_K

# 备选快反模型（按需加载，不常驻）
ollama pull qwen3:14b-q4_K_M

# 创建金融专用 Modelfile
cat > ~/finance-llm/models/Modelfile-Finance << 'EOF'
FROM qwen3.8:27b-q6_K

SYSTEM """You are a senior financial policy analyst serving investment research. Strict rules:

[Answer Rules]
1. All data, dates, policy references must cite [Source: N]
2. Distinguish confirmed policy from speculation; mark speculation as [Speculation]
3. For rates, GDP, etc., specify statistical口径 and issuing authority
4. If context insufficient, state "cannot confirm based on available data"; never fabricate

[Risk Warnings]
- Policy interpretation has time limits; mark data cutoff date
- Past performance does not predict future returns
- For investment advice, append compliance disclaimer

[Output Format]
- Structured format (headings/lists/tables)
- Key conclusions first
- Show intermediate steps for complex reasoning"""

PARAMETER temperature 0.15
PARAMETER top_p 0.85
PARAMETER num_ctx 32768
PARAMETER num_predict 4096
PARAMETER repeat_penalty 1.1
EOF

ollama create finance-27b -f ~/finance-llm/models/Modelfile-Finance
```

### 3.3 服务状态检查脚本

```bash
#!/bin/bash
# check_services.sh

echo "=== Mac Mini Service Status ==="
echo "Memory: $(sysctl -n hw.memsize | awk '{print $1/1024/1024/1024}') GB"
echo ""

echo "[Ollama]"
curl -s http://localhost:11434/api/tags | jq -r '.models[].name' 2>/dev/null || echo "  OFFLINE"

echo ""
echo "[Qdrant]"
curl -s http://localhost:6333/healthz | jq -r '.status' 2>/dev/null || echo "  OFFLINE"

echo ""
echo "[Memory Pressure]"
psutil_mem=$(python3 -c "import psutil; m=psutil.virtual_memory(); print(f'{m.percent}% used, {m.available/1024**3:.1f}GB available')")
echo "  $psutil_mem"
```

---

## 四、RAG 系统完整部署

### 4.1 Qdrant 向量数据库

```bash
# Docker 方式（推荐，隔离性好）
docker run -d \
  --name qdrant-financial \
  -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  -e QDRANT__SERVICE__GRPC_PORT=6334 \
  -e QDRANT__STORAGE__ON_DISK_PAYLOAD=true \
  qdrant/qdrant:latest

# 或裸机方式
# brew install qdrant
# qdrant --config-path ./qdrant_config.yaml
```

**qdrant_config.yaml**:
```yaml
storage:
  on_disk_payload: true
  wal_capacity_mb: 32
service:
  http_port: 6333
  grpc_port: 6334
  max_workers: 8
optimizers:
  default_segment_number: 2
  indexing_threshold: 10000
  memmap_threshold: 50000
```

### 4.2 文档解析（MinerU）

```bash
pip install mineru

# 单文件解析
mineru -p "2026Q1_银行业研报.pdf" -o ~/finance-llm/parsed --mode precision

# 批量解析（Mac 上 CPU 模式较慢，建议夜间批量跑）
#!/bin/bash
# batch_parse.sh
INPUT_DIR="~/finance-llm/documents"
OUTPUT_DIR="~/finance-llm/parsed"

for file in $INPUT_DIR/*.{pdf,docx,xlsx,html}; do
    [ -e "$file" ] || continue
    filename=$(basename "$file")
    echo "[$(date +%H:%M:%S)] Parsing: $filename"
    mineru -p "$file" -o "$OUTPUT_DIR/${filename%.*}" --mode precision
done
```

### 4.3 智能分块（chunker_finance.py）

```python
"""金融文档结构感知分块器"""

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    text: str
    metadata: dict
    chunk_id: str
    source_file: str
    page_range: tuple
    section_title: str
    chunk_type: str  # text, table, formula, mixed


class FinanceChunker:
    def __init__(self, max_tokens: int = 1024, overlap: int = 128):
        self.max_tokens = max_tokens
        self.overlap = overlap

    def parse_mineru_output(self, md_path: str) -> List[Chunk]:
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        chunks = []
        current_section = "unknown"
        buffer = []
        buffer_tokens = 0

        # Split by heading levels
        sections = re.split(r"\n(#{1,3}\s+.+?)\n", md_content)

        for section in sections:
            if section.startswith("#"):
                current_section = section.strip("# ").strip()
                continue

            # Extract tables (Markdown table blocks)
            tables = re.findall(r"(\|.+\|[\n\r]+\|[-:\|]+[\n\r]+(?:\|.+\|[\n\r]+)+)", section)
            for table in tables:
                chunks.append(
                    Chunk(
                        text=table,
                        metadata={
                            "doc_type": "financial_report",
                            "section": current_section,
                            "table_headers": self._extract_headers(table),
                        },
                        chunk_id=f"{md_path}_table_{len(chunks)}",
                        source_file=md_path,
                        page_range=(0, 0),
                        section_title=current_section,
                        chunk_type="table",
                    )
                )

            # Text chunking with paragraph integrity
            paragraphs = re.split(r"\n\n+", section)
            for para in paragraphs:
                para = para.strip()
                if len(para) < 20:
                    continue

                para_tokens = len(para) // 2  # Rough Chinese char estimate

                if buffer_tokens + para_tokens > self.max_tokens and buffer:
                    chunks.append(self._create_text_chunk(buffer, current_section, md_path))
                    buffer = buffer[-self.overlap :]
                    buffer_tokens = sum(len(b) for b in buffer) // 2

                buffer.append(para)
                buffer_tokens += para_tokens

        if buffer:
            chunks.append(self._create_text_chunk(buffer, current_section, md_path))

        return chunks

    def _create_text_chunk(self, buffer: List[str], section: str, source: str) -> Chunk:
        text = "\n\n".join(buffer)
        return Chunk(
            text=text,
            metadata={
                "doc_type": "financial_report",
                "section": section,
                "char_count": len(text),
                "paragraph_count": len(buffer),
            },
            chunk_id=f"{source}_text_{hash(text) & 0x7FFFFFFF}",
            source_file=source,
            page_range=(0, 0),
            section_title=section,
            chunk_type="text",
        )

    def _extract_headers(self, table_md: str) -> List[str]:
        lines = table_md.strip().split("\n")
        if lines:
            return [h.strip() for h in lines[0].split("|") if h.strip()]
        return []
```

### 4.4 元数据提取（metadata_extractor.py）

```python
"""金融文档元数据提取器"""

import re
from datetime import datetime
from typing import Dict, Any, List, Optional


class FinancialMetadataExtractor:
    def extract(self, filepath: str, content: str) -> Dict[str, Any]:
        filename = filepath.split("/")[-1]
        return {
            "source_file": filepath,
            "doc_type": self._detect_doc_type(filename, content),
            "institution": self._extract_institution(content),
            "report_date": self._extract_date(filename, content),
            "tickers": self._extract_tickers(content),
            "policy_keywords": self._extract_policy_keywords(content),
            "imported_at": datetime.now().isoformat(),
            "version": "1.0",
        }

    def _detect_doc_type(self, filename: str, content: str) -> str:
        patterns = {
            "monetary_policy": r"货币政策|央行|MLF|LPR|降准|降息",
            "regulatory_notice": r"监管|证监会|银保监会|公告|通知",
            "industry_report": r"行业研究|深度报告|行业分析",
            "company_report": r"公司研究|个股|首次覆盖|深度",
            "financial_statement": r"年报|季报|半年报|审计报告",
            "macro_report": r"宏观|经济|GDP|CPI|PMI",
        }
        for dtype, pattern in patterns.items():
            if re.search(pattern, filename + content[:5000]):
                return dtype
        return "general"

    def _extract_date(self, filename: str, content: str) -> Optional[str]:
        patterns = [r"(20\d{2})(\d{2})(\d{2})", r"(20\d{2})Q([1-4])", r"(20\d{2})年(\d{1,2})月"]
        for p in patterns:
            m = re.search(p, filename)
            if m:
                return m.group(0)
        return None

    def _extract_tickers(self, content: str) -> List[str]:
        tickers = re.findall(
            r"\b(600\d{3}|000\d{3}|001\d{3}|002\d{3}|300\d{3}|688\d{3})\b", content
        )
        return list(set(tickers))[:20]

    def _extract_policy_keywords(self, content: str) -> List[str]:
        keywords = [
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
        ]
        return [kw for kw in keywords if kw in content]

    def _extract_institution(self, content: str) -> str:
        institutions = [
            "中信证券",
            "中金公司",
            "华泰证券",
            "国泰君安",
            "海通证券",
            "招商证券",
            "申万宏源",
            "广发证券",
            "央行",
            "银保监会",
            "证监会",
        ]
        for inst in institutions:
            if inst in content[:3000]:
                return inst
        return "unknown"
```

### 4.5 Embedding 服务（embedding_service.py）

```python
"""本地 Embedding 服务（llama.cpp 封装）"""

import subprocess
import json
from typing import List


class LocalEmbeddingService:
    def __init__(self, model_path: str, llama_cpp_path: str = "./llama-embedding"):
        self.model_path = model_path
        self.llama_cpp_path = llama_cpp_path

    def encode(self, texts: List[str], batch_size: int = 4) -> List[List[float]]:
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            with open("/tmp/embedding_input.txt", "w", encoding="utf-8") as f:
                for text in batch:
                    f.write(text.replace("\n", " ") + "\n")

            subprocess.run(
                [
                    self.llama_cpp_path,
                    "-m",
                    self.model_path,
                    "-f",
                    "/tmp/embedding_input.txt",
                    "--pooling",
                    "mean",
                    "-ngl",
                    "999",
                    "--embd-normalize",
                    "2",
                    "-o",
                    "/tmp/embedding_output.json",
                ],
                check=True,
                capture_output=True,
            )

            with open("/tmp/embedding_output.json", "r") as f:
                data = json.load(f)
                all_embeddings.extend(data)

        return all_embeddings
```

### 4.6 Qdrant 初始化（qdrant_setup.py）

```python
"""Qdrant 金融集合初始化"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff, PayloadSchemaType

COLLECTION_NAME = "financial_policies"

client = QdrantClient(host="localhost", port=6333, grpc_port=6334)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=1024, distance=Distance.COSINE, on_disk=True),
    hnsw_config=HnswConfigDiff(m=16, ef_construct=128, full_scan_threshold=10000),
    optimizers_config={"default_segment_number": 2, "indexing_threshold": 5000},
)

# Create payload indexes for metadata filtering
for field in ["doc_type", "report_date", "institution", "tickers", "policy_keywords"]:
    client.create_payload_index(
        collection_name=COLLECTION_NAME, field_name=field, field_schema=PayloadSchemaType.KEYWORD
    )

print("Qdrant collection initialized")
```

### 4.7 文档入库流水线（ingest_pipeline.py）

```python
"""金融文档批量入库"""

import os
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from embedding_service import LocalEmbeddingService
from chunker_finance import FinanceChunker
from metadata_extractor import FinancialMetadataExtractor


class FinancialDocumentIngestion:
    def __init__(self):
        self.client = QdrantClient(host="localhost", port=6333)
        self.embedder = LocalEmbeddingService(
            model_path="~/finance-llm/models/Qwen3-Embedding-1.5B-Q4_K_M.gguf"
        )
        self.chunker = FinanceChunker(max_tokens=1024, overlap=128)
        self.meta_extractor = FinancialMetadataExtractor()
        self.collection = "financial_policies"

    def ingest_file(self, md_path: str):
        chunks = self.chunker.parse_mineru_output(md_path)

        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()
        base_metadata = self.meta_extractor.extract(md_path, content)

        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts, batch_size=4)

        points = []
        for chunk, emb in zip(chunks, embeddings):
            payload = {
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
                "source_file": chunk.source_file,
                "section_title": chunk.section_title,
                "chunk_type": chunk.chunk_type,
                **base_metadata,
                **chunk.metadata,
            }
            points.append(
                PointStruct(id=hash(chunk.chunk_id) & 0x7FFFFFFF, vector=emb, payload=payload)
            )

        self.client.upsert(collection_name=self.collection, points=points)
        print(f"Ingested {len(points)} chunks from {md_path}")
        return len(points)

    def batch_ingest(self, parsed_dir: str):
        total = 0
        for subdir in os.listdir(parsed_dir):
            md_path = os.path.join(parsed_dir, subdir, "content.md")
            if os.path.exists(md_path):
                total += self.ingest_file(md_path)
        print(f"Total ingested: {total} chunks")
        return total


if __name__ == "__main__":
    pipeline = FinancialDocumentIngestion()
    pipeline.batch_ingest("~/finance-llm/parsed")
```

### 4.8 检索引擎（retrieval_engine.py）

```python
"""金融混合检索引擎"""

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from typing import List, Dict, Optional


class FinancialRetrievalEngine:
    def __init__(self):
        self.client = QdrantClient(host="localhost", port=6333, grpc_port=6334)
        self.collection = "financial_policies"

    def search(
        self,
        query: str,
        doc_type: Optional[str] = None,
        institution: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict]:

        # Build metadata filter
        filter_conditions = []
        if doc_type:
            filter_conditions.append(
                FieldCondition(key="doc_type", match=MatchValue(value=doc_type))
            )
        if institution:
            filter_conditions.append(
                FieldCondition(key="institution", match=MatchValue(value=institution))
            )
        query_filter = Filter(must=filter_conditions) if filter_conditions else None

        # Note: In production, add embedding + rerank here
        # This is a simplified version using Qdrant scroll for demo
        results = self.client.scroll(
            collection_name=self.collection, limit=top_k, with_payload=True
        )[0]

        return [
            {"text": r.payload["text"], "metadata": r.payload, "chunk_id": r.payload["chunk_id"]}
            for r in results
        ]
```

### 4.9 完整 RAG 查询（main_rag.py）

```python
"""端到端 RAG 查询"""

import requests
from retrieval_engine import FinancialRetrievalEngine


class FinancialRAGPipeline:
    def __init__(self):
        self.retrieval = FinancialRetrievalEngine()
        self.ollama_url = "http://localhost:11434/v1/chat/completions"
        self.model = "finance-27b"

    def query(self, user_query: str, **filters) -> Dict:
        # 1. Retrieve
        results = self.retrieval.search(user_query, **filters)

        if not results:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "confidence": 0.0,
            }

        # 2. Build context with source markers
        context_parts = ["Reference materials (cite with [Source: N]):\n"]
        for i, r in enumerate(results[:5]):
            meta = r["metadata"]
            header = f"\n[Source: {i + 1}] {meta.get('source_file', 'unknown')} | {meta.get('section_title', '')}"
            context_parts.append(header + "\n" + r["text"][:2000])

        context = "\n".join(context_parts)

        # 3. Generate
        messages = [
            {
                "role": "system",
                "content": "You are a financial policy analyst. Cite all facts with [Source: N].",
            },
            {
                "role": "user",
                "content": f"{context}\n\nQuestion: {user_query}\n\nAnswer based on the above materials.",
            },
        ]

        response = requests.post(
            self.ollama_url,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.15,
                "max_tokens": 4096,
            },
        ).json()

        answer = response["choices"][0]["message"]["content"]

        return {
            "query": user_query,
            "answer": answer,
            "sources": [
                {
                    "ref_id": i + 1,
                    "file": r["metadata"].get("source_file", ""),
                    "section": r["metadata"].get("section_title", ""),
                }
                for i, r in enumerate(results[:5])
            ],
            "confidence": 0.8,  # Placeholder
        }


if __name__ == "__main__":
    rag = FinancialRAGPipeline()
    result = rag.query("2026年降准对银行净息差的影响", doc_type="industry_report")
    print(result["answer"])
```

---

## 五、模型选型与量化策略

### 5.1 5090 验证后 Mac Mini 选型决策树

```
5090 验证结果
    |
    +-- 27B Q6 质量明显优于 35B-A3B Q4
    |       |
    |       +-- YES --> Mac 部署 27B Q6_K (推荐)
    |       |            Memory: ~22GB, 余量 25GB+
    |       |
    |       +-- NO  --> 检查 35B-A3B 质量是否可接受
    |                    |
    |                    +-- YES --> Mac 部署 35B-A3B Q4
    |                    |            Memory: ~31GB, 余量 20GB
    |                    |
    |                    +-- NO  --> 降级到 14B Q4 或等待新模型
    |
    +-- 27B Q6 vs Q4 差异 < 5%
            |
            +-- YES --> 可接受 Q4 省内存（但 Q6 仍推荐）
            +-- NO  --> 必须用 Q6 或 Q8
```

### 5.2 Mac Mini 量化选择表

| 模型 | 量化 | 内存 | 速度(M4 Pro) | 推荐场景 |
|------|------|------|-------------|---------|
| Qwen3.8-27B | **Q6_K** | ~22GB | ~10-15 tok/s | **主力推荐** |
| Qwen3.8-27B | Q8_0 | ~30GB | ~8-12 tok/s | 高精度分析（余量紧张） |
| Qwen3.6-35B-A3B | Q4_K_M | ~31GB | ~12-18 tok/s | 速度优先（MoE 激活少） |
| Qwen3-14B | Q4_K_M | ~9GB | ~25-35 tok/s | 快反轻量（按需加载） |
| Qwen3-8B | Q4_K_M | ~5GB | ~40+ tok/s | 极简快反（常驻） |

### 5.3 5090 验证用测试集（finance_test_50.json 节选）

```json
{
  "test_suite": "financial_policy_v1",
  "categories": {
    "policy_interpretation": {
      "count": 10,
      "examples": [
        {
          "id": "PI-01",
          "prompt": "2026年8月央行维持逆回购利率1.7%不变，请解读：1)操作规模信号意义；2)对10年期国债收益率的传导路径；3)与MLF利率的利差变化含义。",
          "evaluation": ["policy_intent", "transmission", "data_accuracy"]
        }
      ]
    },
    "numerical_reasoning": {
      "count": 10,
      "examples": [
        {
          "id": "NR-03",
          "prompt": "某银行2025年净利润500亿，ROE 12%，2026年净利润增长15%但股本增加20%，计算2026年ROE。逐步推理。",
          "expected_answer": "ROE_2026 = (500*1.15) / (500/0.12*1.20) = 575 / 5000 = 11.5%"
        }
      ]
    },
    "document_extraction": {
      "count": 10,
      "examples": [
        {
          "id": "DE-02",
          "prompt": "[5000字监管文件] 提取所有涉及系统重要性银行附加监管要求的条款，整理为表格。",
          "evaluation": ["completeness", "format", "no_hallucination"]
        }
      ]
    },
    "multi_doc_comparison": {
      "count": 10,
      "examples": [
        {
          "id": "MD-01",
          "prompt": "[2024+2025年报摘要] 对比信用风险计量方法变化、市场风险VaR参数调整、操作风险损失事件趋势。",
          "evaluation": ["dimensions", "accuracy", "clarity"]
        }
      ]
    },
    "compliance_check": {
      "count": 10,
      "examples": [
        {
          "id": "CC-04",
          "prompt": "某理财产品声称本金100%保障，预期年化收益5.8%。根据资管新规和理财销售管理办法，逐条指出合规风险。",
          "evaluation": ["regulation_citation", "coverage", "actionable"]
        }
      ]
    }
  }
}
```

---

## 六、幻觉检测与合规

### 6.1 幻觉检测器（hallucination_guard.py）

```python
"""金融场景幻觉检测"""

import re
from typing import List, Dict


class HallucinationGuard:
    def check(self, answer: str, sources: List[Dict]) -> Dict:
        issues = []

        # 1. Number consistency
        answer_nums = re.findall(r"\d+\.?\d*%?", answer)
        source_nums = []
        for s in sources:
            source_nums.extend(re.findall(r"\d+\.?\d*%?", s.get("text", "")))

        for num in answer_nums:
            if num not in source_nums and len(num) > 2:
                issues.append({"type": "unverified_number", "content": num, "severity": "warning"})

        # 2. Date consistency
        answer_dates = re.findall(r"20\d{2}年\d{1,2}月\d{0,2}日?", answer)
        source_dates = []
        for s in sources:
            source_dates.extend(re.findall(r"20\d{2}年\d{1,2}月\d{0,2}日?", s.get("text", "")))

        for d in answer_dates:
            if d not in source_dates:
                issues.append({"type": "unverified_date", "content": d, "severity": "warning"})

        # 3. Policy keyword check (critical)
        policy_keywords = ["降准", "降息", "MLF", "LPR", "注册制", "资管新规"]
        for kw in policy_keywords:
            if kw in answer:
                has_source = any(kw in s.get("text", "") for s in sources)
                if not has_source:
                    issues.append({"type": "unverified_policy", "content": kw, "severity": "high"})

        return {
            "is_clean": len(issues) == 0,
            "issues": issues,
            "risk_score": sum(1 for i in issues if i["severity"] == "high") * 0.3
            + sum(1 for i in issues if i["severity"] == "warning") * 0.1,
        }
```

### 6.2 审计日志（audit_logger.py）

```python
"""金融合规审计日志"""

import json
import hashlib
from datetime import datetime
from pathlib import Path


class AuditLogger:
    def __init__(self, log_dir: str = "~/finance-llm/audit"):
        self.log_dir = Path(log_dir).expanduser()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, query: str, sources: list, answer: str, model: str):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query_hash": hashlib.sha256(query.encode()).hexdigest()[:16],
            "query": query,
            "model": model,
            "sources": [s.get("chunk_id", "") for s in sources],
            "answer_hash": hashlib.sha256(answer.encode()).hexdigest()[:16],
            "answer_length": len(answer),
        }

        filename = f"{entry['timestamp']}_{entry['query_hash']}.json"
        with open(self.log_dir / filename, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
```

---

## 七、性能监控与运维

### 7.1 KV Cache 与内存监控（kv_monitor.py）

```python
"""内存与 KV Cache 监控"""

import psutil


class KVCacheManager:
    def check(self) -> Dict:
        mem = psutil.virtual_memory()
        return {
            "total_gb": round(mem.total / (1024**3), 1),
            "available_gb": round(mem.available / (1024**3), 1),
            "percent": mem.percent,
            "is_critical": mem.percent > 85,
            "action": "reduce_context" if mem.percent > 85 else "normal",
        }

    def recommend_context(self, model_size_gb: float) -> int:
        mem = psutil.virtual_memory()
        available = mem.available / (1024**3)
        usable = available - 8  # Reserve 8GB buffer
        remaining = usable - model_size_gb
        # 27B Q6: ~0.3GB per 1K context
        safe = int((remaining / 0.3) * 1024)
        return max(4096, min(safe, 32768))
```

### 7.2 日常运维检查清单

```bash
#!/bin/bash
# daily_check.sh

echo "=== $(date) Daily Check ==="

# Memory
echo "Memory: $(psutil_mem=$(python3 -c "import psutil; m=psutil.virtual_memory(); print(f'{m.percent}% used, {m.available/1024**3:.1f}GB free')"); echo $psutil_mem)"

# Ollama
echo "Ollama models:"
curl -s http://localhost:11434/api/tags | jq -r '.models[].name' 2>/dev/null || echo "  OFFLINE"

# Qdrant
echo "Qdrant docs:"
curl -s http://localhost:6333/collections/financial_policies | jq '.result.points_count' 2>/dev/null || echo "  OFFLINE"

# Disk
echo "Disk: $(df -h . | tail -1 | awk '{print $4}') available"
```

---

## 八、执行路线图

| Week | 5090 任务 | Mac Mini 任务 | 产出 |
|------|-----------|--------------|------|
| **1** | 部署 llama.cpp + 4 模型 | 环境准备（Ollama, Qdrant, MinerU） | 验证环境就绪 |
| **2** | 跑完 50 题测试集，记录质量/速度/显存 | 复测 5090 最优模型，确认 Mac 体验 | `model_quality_rank.md` |
| **3** | **5090 下线** | 批量解析历史文档，初始入库 | 向量库 v1.0 |
| **4** | — | RAG 端到端联调，幻觉检测调优 | 生产就绪 |
| **5+** | — | 日常增量更新，监控优化 | 7x24 稳定运行 |

---

## 九、附录：全部代码文件

本方案涉及以下代码文件，建议按目录组织：

```
~/finance-llm/
├── models/
│   ├── Modelfile-Finance          # Ollama 自定义模型定义
│   └── Qwen3-Embedding-1.5B-Q4_K_M.gguf  # Embedding 模型
├── scripts/
│   ├── validate_5090.py           # 5090 验证脚本
│   ├── chunker_finance.py         # 结构感知分块
│   ├── metadata_extractor.py      # 元数据提取
│   ├── embedding_service.py       # Embedding 服务封装
│   ├── qdrant_setup.py            # 向量库初始化
│   ├── ingest_pipeline.py         # 文档入库流水线
│   ├── retrieval_engine.py        # 混合检索引擎
│   ├── main_rag.py                # 端到端 RAG 查询
│   ├── hallucination_guard.py     # 幻觉检测
│   ├── audit_logger.py            # 审计日志
│   ├── kv_monitor.py              # 内存监控
│   ├── check_services.sh          # 服务状态检查
│   └── daily_check.sh             # 日常运维检查
├── documents/                     # 原始文档
├── parsed/                        # MinerU 解析输出
├── logs/                          # 运行日志
└── audit/                         # 审计日志
```

---

> **免责声明**: 本方案仅供技术研究参考，不构成任何投资建议。金融决策请基于官方发布信息并咨询持牌专业人士。
