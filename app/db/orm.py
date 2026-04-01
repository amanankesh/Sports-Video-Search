import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Clip(Base):
    __tablename__ = "clips"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    title: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    sport: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    player: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    team: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    competition: Mapped[str | None] = mapped_column(String(256), nullable=True)
    season_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    action_type: Mapped[str | None] = mapped_column(String(256), nullable=True)
    action_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    visual_quality: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    context_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    engagement: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    completeness: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
