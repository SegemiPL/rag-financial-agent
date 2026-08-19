from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "financial_policies"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "finance-27b"
    embedding_model_path: Path = ROOT / "models/Qwen3-Embedding-1.5B-Q4_K_M.gguf"
    llama_embedding_bin: str = "llama-embedding"
    embedding_dimension: int = 1024
    rag_top_k: int = 5
    audit_dir: Path = ROOT / "audit"


settings = Settings()
