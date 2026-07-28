from app.config import settings


def uses_sqlite() -> bool:
    return settings.database_url.startswith("sqlite")
