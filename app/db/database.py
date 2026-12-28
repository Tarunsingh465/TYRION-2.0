from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.logger import get_logger
from app.db.models import Base

logger = get_logger()

DEFAULT_SQLITE_URL = "sqlite:///data/tyrion_local.db"

_db_lock = threading.Lock()
_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_initialized_url: str | None = None


def normalize_database_url(raw_url: str | None) -> str:
    """
    Normalize user-supplied DATABASE_URL for SQLAlchemy drivers.

    Supports:
    - Supabase / standard PostgreSQL URLs (`postgres://` or `postgresql://`) -> `postgresql+psycopg://`
    - Local MySQL URLs (`mysql://` or `mysql+pymysql://`) -> `mysql+pymysql://`
    - SQLite URLs (`sqlite:///...`) or blank -> `sqlite:///data/tyrion_local.db`
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return DEFAULT_SQLITE_URL

    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    if cleaned.startswith("mysql://"):
        return "mysql+pymysql://" + cleaned[len("mysql://") :]
    return cleaned


def _create_db_engine(db_url: str) -> Engine:
    if db_url.startswith("sqlite"):
        if db_url.startswith("sqlite:///") and not db_url.endswith(":memory:"):
            db_path = Path(db_url[len("sqlite:///") :])
            db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    connect_args: dict = {}
    if db_url.startswith(("postgresql+", "mysql+")):
        connect_args["connect_timeout"] = 10

    return create_engine(
        db_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        pool_recycle=300,
        future=True,
    )


def init_db(database_url: str | None = None) -> Engine:
    """Initialize SQLAlchemy engine, create tables if needed, and return engine."""
    global _engine, _SessionLocal, _initialized_url

    target_url = normalize_database_url(
        database_url if database_url is not None else settings.DATABASE_URL
    )

    with _db_lock:
        if _engine is not None and _initialized_url == target_url:
            return _engine

        if _engine is not None:
            _engine.dispose()

        _engine = _create_db_engine(target_url)
        Base.metadata.create_all(bind=_engine)
        _SessionLocal = sessionmaker(
            bind=_engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        _initialized_url = target_url

        backend_label = target_url.split("://", 1)[0].split("+", 1)[0]
        logger.info(f"Session audit database initialized ({backend_label}).")
        return _engine


def reset_engine_for_testing() -> None:
    """Dispose cached engine/sessionmaker so tests can rebind DATABASE_URL cleanly."""
    global _engine, _SessionLocal, _initialized_url
    with _db_lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _SessionLocal = None
        _initialized_url = None


@contextmanager
def get_db_session(database_url: str | None = None) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    init_db(database_url=database_url)
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
