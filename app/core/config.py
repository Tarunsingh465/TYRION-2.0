from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from .env
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    NVIDIA_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    PINECONE_API_KEY: str = ""

    # Vision & Multimodal OCR
    VISION_PROVIDER: str = "gemini"
    VISION_MODEL: str = "gemini-2.5-flash-lite"
    ENABLE_IMAGE_ANALYSIS: bool = True
    ALLOW_CLOUD_VISION_PROCESSING: bool = True
    IMAGE_MAX_SIZE_MB: int = 15
    IMAGE_MAX_PIXELS: int = 25000000
    VISION_MAX_RETRIES: int = 3
    VISION_TIMEOUT_SECONDS: int = 60

    # API Request Control, Quota Protection & Caching
    VISION_CONCURRENCY: int = 1
    VISION_MAX_CALLS_PER_UPLOAD: int = 5
    VISION_DAILY_CALL_BUDGET: int = 50
    VISION_RETRY_LIMIT: int = 3
    VISION_LOCAL_FIRST: bool = True
    VISION_REQUIRE_USER_CONSENT: bool = True
    VISION_CACHE_DIR: str = ".cache/vision"
    EMBEDDING_CACHE_DIR: str = ".cache/embeddings"

    # Pinecone
    PINECONE_INDEX_NAME: str = "tyrion-2-0"
    PINECONE_NAMESPACE: str = "default"

    # Database & Multi-Tenant Session Isolation
    DATABASE_URL: str = ""
    SESSION_TTL_MINUTES: int = 120

    # Security Hardening
    BACKEND_API_KEY: str = ""
    ADMIN_API_KEY: str = ""
    ALLOWED_ORIGINS: str = "*"
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 60
    MAX_FILES_PER_UPLOAD: int = 10
    MAX_ACTIVE_DOCS_PER_SESSION: int = 25
    HIDE_API_DOCS: bool = False

    # Models & Endpoints
    LLM_BASE_URL: str | None = None
    LLM_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    EMBEDDING_DIMENSION: int = 3072

    @property
    def active_llm_api_key(self) -> str:
        return self.NVIDIA_API_KEY or self.OPENROUTER_API_KEY

    @property
    def active_llm_base_url(self) -> str:
        if self.LLM_BASE_URL:
            return self.LLM_BASE_URL
        if self.NVIDIA_API_KEY:
            return "https://integrate.api.nvidia.com/v1"
        return "https://openrouter.ai/api/v1"

    # Retrieval
    TOP_K: int = Field(default=5)
    RAG_SIMILARITY_THRESHOLD: float = Field(default=0.65)
    BM25_SIMILARITY_THRESHOLD: float = Field(default=5.0)

    # Chunking
    CHUNK_SIZE: int = Field(default=1000)
    CHUNK_OVERLAP: int = Field(default=200)

    # Application
    APP_NAME: str = "TYRION-2.0"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    """
    return Settings()


settings = get_settings()
