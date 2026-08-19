# Financial RAG Agent

面向 Mac Mini 64GB 的本地金融政策研究 RAG 项目。仓库按
`financial_rag_deployment_guide.md` 初始化，包含 Qdrant、文档分块与元数据提取、
本地 GGUF embedding、检索、Ollama 生成、幻觉检查、审计和运维脚本。

## 快速开始

前置条件：Python 3.11–3.13、`uv`、Docker（或本机 Qdrant）、Ollama。

```bash
cp .env.example .env
uv sync
docker compose up -d qdrant
uv run python scripts/qdrant_setup.py
```

将 embedding GGUF 放入 `models/`，并确保 `llama-embedding` 在 `PATH` 中。然后把
MinerU 生成的 Markdown 放到 `parsed/<文档名>/content.md`：

```bash
uv run python scripts/ingest_pipeline.py parsed
uv run python scripts/main_rag.py "降准对银行净息差有什么影响？"
```

创建文档中定义的 Ollama 金融模型：

```bash
ollama create finance-27b -f models/Modelfile-Finance
```

模型名称可能随 Ollama registry 变化；若 `FROM` 中的模型尚不可用，请在 `.env` 和
Modelfile 中改为已完成验证的本地模型。

## 常用命令

```bash
make test          # 单元测试
make lint          # 静态检查
make check         # 服务健康检查
make qdrant-up     # 启动向量库
make qdrant-down   # 停止向量库（数据保留）
```

原始金融资料和模型默认不提交 Git。系统输出仅供研究，不构成投资建议。

## RTX 5090 模型验证

5090 阶段采用单模型顺序加载，避免四个模型同时占用 32GB 显存。完整操作说明见
[`validation/README_5090.md`](validation/README_5090.md)。
