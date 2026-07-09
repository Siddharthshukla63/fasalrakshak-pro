"""
FasalRakshak Pro — Database
---------------------------
SQLite via SQLAlchemy. Stores every analysis as a Batch row.
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, timezone
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "fasalrakshak.db")
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class Batch(Base):
    __tablename__ = "batches"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    commodity = Column(String, nullable=False)
    temp = Column(Float, nullable=False)
    humidity = Column(Float, nullable=False)
    days_stored = Column(Float, nullable=False)
    damage_score = Column(Float, nullable=False)
    remaining_days = Column(Float, nullable=False)
    risk_tier = Column(String, nullable=False)
    estimated_loss_pct = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "commodity": self.commodity,
            "temp": self.temp,
            "humidity": self.humidity,
            "days_stored": self.days_stored,
            "damage_score": self.damage_score,
            "remaining_days": self.remaining_days,
            "risk_tier": self.risk_tier,
            "estimated_loss_pct": self.estimated_loss_pct,
            "confidence": self.confidence,
        }


def init_db():
    Base.metadata.create_all(bind=engine)
