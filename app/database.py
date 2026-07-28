import time
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import settings
from app.db_utils import uses_sqlite

Base = declarative_base()

connect_args = {"check_same_thread": False} if uses_sqlite() else {}

engine: Engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    connect_args=connect_args,
)
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def wait_for_database(
    max_retries: int = 30,
    delay_seconds: float = 1.0,
) -> None:
    last_error: Exception | None = None

    for _ in range(max_retries):
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return
        except Exception as error:
            last_error = error
            time.sleep(delay_seconds)

    raise RuntimeError("Database is unavailable.") from last_error


def init_database() -> None:
    import app.models  # noqa: F401

    if uses_sqlite():
        Base.metadata.create_all(bind=engine)
        with engine.connect() as connection:
            for col_def in [
                "ADD COLUMN file_hash TEXT",
                "ADD COLUMN page_count INTEGER NOT NULL DEFAULT 1",
                "ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0",
            ]:
                try:
                    connection.execute(text(f"ALTER TABLE documents {col_def};"))
                    connection.commit()
                except Exception:
                    pass
        return

    wait_for_database()
    try:
        with engine.connect() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            connection.commit()
    except Exception:
        pass

    Base.metadata.create_all(bind=engine)

