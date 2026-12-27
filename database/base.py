from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import Engine, create_engine, event, select, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from config.settings import AppSettings, load_settings
from database.migrations import v001_initial
from database.models import SchemaMigrationModel

logger = logging.getLogger(__name__)

MIGRATIONS = [v001_initial]


def _normalize_postgres_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]
    if "sslmode=" not in url and "localhost" not in url and "127.0.0.1" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}sslmode=require"
    return url


class DatabaseManager:
    """Manages SQLAlchemy engine, pooling, Neon cold-start retries, and forward migrations."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        override_url: str | None = None,
        max_retries: int = 3,
    ) -> None:
        self.settings = settings or load_settings()
        self.max_retries = max_retries
        self.provider = "sqlite"
        self.url = ""
        self.engine: Engine
        self.SessionLocal: sessionmaker[Session]
        self._init_engine(override_url)

    def _init_engine(self, override_url: str | None = None) -> None:
        raw_url = override_url or self.settings.database_url
        if raw_url and not raw_url.startswith("sqlite"):
            self.provider = "neon"
            self.url = _normalize_postgres_url(raw_url)
            self.engine = create_engine(
                self.url,
                pool_size=3,
                max_overflow=5,
                pool_pre_ping=True,
                pool_recycle=300,
                connect_args={"connect_timeout": 10},
                future=True,
            )
        else:
            self.provider = "sqlite"
            if raw_url and raw_url.startswith("sqlite"):
                self.url = raw_url
            else:
                db_path: Path = self.settings.sqlite_path
                db_path.parent.mkdir(parents=True, exist_ok=True)
                self.url = f"sqlite:///{db_path.as_posix()}"

            connect_args = {"check_same_thread": False}
            self.engine = create_engine(
                self.url,
                connect_args=connect_args,
                pool_pre_ping=True,
                future=True,
            )

            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys=ON;")
                if ":memory:" not in self.url:
                    cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False
        )

    def _execute_with_retry(self, fn: Any) -> Any:
        delay = 0.6
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except OperationalError as exc:
                last_exc = exc
                logger.warning(
                    "Database operational error (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    type(exc).__name__,
                )
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2
        if last_exc:
            raise last_exc
        raise RuntimeError("Database retry loop exited unexpectedly.")

    def run_migrations(self) -> list[str]:
        """Run forward-only migrations idempotently and return newly applied version IDs."""
        applied_now: list[str] = []

        def _migrate() -> None:
            SchemaMigrationModel.__table__.create(bind=self.engine, checkfirst=True)
            with self.SessionLocal() as session:
                existing = {
                    row[0]
                    for row in session.execute(
                        select(SchemaMigrationModel.version)
                    ).all()
                }
                for mig in MIGRATIONS:
                    if mig.VERSION not in existing:
                        mig.upgrade(self.engine)
                        session.add(
                            SchemaMigrationModel(
                                version=mig.VERSION,
                                description=mig.DESCRIPTION,
                                applied_at=datetime.utcnow(),
                            )
                        )
                        session.commit()
                        applied_now.append(mig.VERSION)
                    else:
                        # Ensure any newly added tables exist without dropping existing data
                        mig.upgrade(self.engine)

        self._execute_with_retry(_migrate)
        return applied_now

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def health_check(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            def _ping() -> list[str]:
                with self.engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                with self.SessionLocal() as s:
                    try:
                        return [
                            r[0]
                            for r in s.execute(
                                select(SchemaMigrationModel.version)
                            ).all()
                        ]
                    except SQLAlchemyError:
                        return []

            versions = self._execute_with_retry(_ping)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "healthy": True,
                "provider": self.provider,
                "latency_ms": latency_ms,
                "migrations": versions,
                "target": (
                    "Neon PostgreSQL (SSL pooled)"
                    if self.provider == "neon"
                    else f"SQLite ({self.url.replace('sqlite:///', '')})"
                ),
            }
        except Exception as exc:
            return {
                "healthy": False,
                "provider": self.provider,
                "error": f"{type(exc).__name__}: {exc}",
                "migrations": [],
            }

    def dispose(self) -> None:
        """Cleanly close pooled DB connections and release file locks (important on Windows)."""
        self.engine.dispose()
