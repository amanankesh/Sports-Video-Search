"""Shared SQLAlchemy declarative base for all ORM tables."""
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Subclass this for models included in ``Base.metadata.create_all``."""
