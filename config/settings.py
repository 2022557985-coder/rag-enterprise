# ============================================================
# 企业私有化RAG智能问答知识库系统 - 全局配置管理
# 从 .env 文件加载所有可配置参数
# ============================================================

import os
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

# 加载 .env 文件（项目根目录）
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """全局配置类，从环境变量读取所有配置项"""

    # ==================== 项目路径 ====================
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    DOCUMENTS_DIR: Path = DATA_DIR / "documents"
    MODELS_DIR: Path = BASE_DIR / "models"

    # ==================== 模型路径 ====================
    EMBEDDING_MODEL_PATH: str = os.getenv("EMBEDDING_MODEL_PATH", "./models/bge-large-zh-v1.5")
    RERANKER_MODEL_PATH: str = os.getenv("RERANKER_MODEL_PATH", "./models/bge-reranker-large")
    LLM_MODEL_PATH: str = os.getenv("LLM_MODEL_PATH", "./models/qwen2-7b-instruct-q4_k_m.gguf")
    LLAMA_CPP_BIN: str = os.getenv("LLAMA_CPP_BIN", "llama-server")

    # ==================== 向量库配置 ====================
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/vector_db")
    VECTOR_TOP_K: int = int(os.getenv("VECTOR_TOP_K", "10"))
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "5"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))

    # ==================== 文档分块配置 ====================
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    SEMANTIC_CHUNK_THRESHOLD: float = float(os.getenv("SEMANTIC_CHUNK_THRESHOLD", "0.6"))

    # ==================== LLM推理配置 ====================
    LLM_SERVER_HOST: str = os.getenv("LLM_SERVER_HOST", "127.0.0.1")
    LLM_SERVER_PORT: int = int(os.getenv("LLM_SERVER_PORT", "8081"))
    LLM_CONTEXT_SIZE: int = int(os.getenv("LLM_CONTEXT_SIZE", "4096"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_N_GPU_LAYERS: int = int(os.getenv("LLM_N_GPU_LAYERS", "0"))

    # ==================== API服务配置 ====================
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_KEYS: List[str] = [
        key.strip() for key in os.getenv("API_KEYS", "sk-rag-enterprise-admin-key-2024").split(",") if key.strip()
    ]
    ADMIN_USERNAME: str = os.getenv("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD: str = os.getenv("ADMIN_PASSWORD", "admin123456")
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-this-to-a-random-secret-key")
    JWT_EXPIRE_HOURS: int = int(os.getenv("JWT_EXPIRE_HOURS", "24"))

    # ==================== 限流配置 ====================
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    MAX_QUEUE_SIZE: int = int(os.getenv("MAX_QUEUE_SIZE", "100"))

    # ==================== 日志配置 ====================
    LOG_DIR: str = os.getenv("LOG_DIR", "./data/logs")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_RETENTION_DAYS: int = int(os.getenv("LOG_RETENTION_DAYS", "30"))

    # ==================== 文件上传配置 ====================
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
    ALLOWED_EXTENSIONS: List[str] = [
        ext.strip().lower() for ext in os.getenv("ALLOWED_EXTENSIONS", "pdf,docx,xlsx,md,txt,csv").split(",") if ext.strip()
    ]

    # ==================== 安全配置 ====================
    MAX_INPUT_LENGTH: int = int(os.getenv("MAX_INPUT_LENGTH", "2000"))
    ENABLE_DESENSITIZE: bool = os.getenv("ENABLE_DESENSITIZE", "true").lower() == "true"
    ENABLE_CONTENT_FILTER: bool = os.getenv("ENABLE_CONTENT_FILTER", "true").lower() == "true"

    @property
    def llm_server_url(self) -> str:
        """获取 LLM 服务完整 URL"""
        return f"http://{self.LLM_SERVER_HOST}:{self.LLM_SERVER_PORT}/v1"

    @classmethod
    def ensure_directories(cls):
        """确保所有必要的目录存在"""
        for dir_path in [cls.DOCUMENTS_DIR, cls.CHROMA_PERSIST_DIR, cls.LOG_DIR, cls.MODELS_DIR]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


# 全局配置单例
settings = Settings()