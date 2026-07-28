import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault(
    "DATABASE_URL",
    "sqlite:///./test_support.db",
)
os.environ.setdefault("CHAT_MODEL", "gpt-4o-mini")
os.environ.setdefault("EMBEDDING_MODEL", "text-embedding-3-small")
os.environ.setdefault("TESTING", "true")
