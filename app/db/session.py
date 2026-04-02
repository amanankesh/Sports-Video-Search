"""SQLAlchemy engine and session factory (connection pool tuned for API + ingest)."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_recycle=1800,
    echo=settings.environment == "development",
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI dependency pattern (yield session); unused by current routes but ready for DI."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
