from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    database_url: str

    chat_model: str
    embedding_model: str

    top_k: int = 5
    chunk_size: int = 700
    chunk_overlap: int = 100
    max_context_chars: int = 12_000
    similarity_threshold: float = 0.35
    embedding_dimensions: int = 1536

    api_key: str | None = None
    log_level: str = "INFO"
    cors_origins: str = "*"
    testing: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


settings = Settings()
