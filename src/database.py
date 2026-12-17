"""Database tables and connection.

Uses Postgres when DATABASE_URL is set, and a local SQLite file otherwise,
so the project also runs on a laptop with no setup.
"""
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import JSON, DateTime, Float, ForeignKey, LargeBinary, String, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, deferred, mapped_column, relationship, sessionmaker

load_dotenv()


def get_database_url():
    url = os.getenv("DATABASE_URL", "").strip() or "sqlite:///nexus.db"
    # Hosts give "postgres://..." or "postgresql://..."; SQLAlchemy also needs the driver name
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


DATABASE_URL = get_database_url()
IS_SQLITE = DATABASE_URL.startswith("sqlite")

# pool_pre_ping reconnects if the database closed an idle connection
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False, "timeout": 30} if IS_SQLITE else {},
)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

if IS_SQLITE:
    @event.listens_for(engine, "connect")
    def turn_on_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Visitor(Base):
    """One browser. The id is a random value kept in a cookie."""
    __tablename__ = "visitors"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    # The model this visitor is looking at. Empty means the shared demo model.
    current_model_id: Mapped[int | None] = mapped_column(default=None)


class Dataset(Base):
    """An uploaded CSV file. visitor_id is empty for the shared demo dataset."""
    __tablename__ = "datasets"
    __table_args__ = {"sqlite_autoincrement": True}
    id: Mapped[int] = mapped_column(primary_key=True)
    visitor_id: Mapped[str | None] = mapped_column(ForeignKey("visitors.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(200))
    profile: Mapped[dict] = mapped_column(JSON)  # row count, missing values, correlations
    csv_data: Mapped[bytes] = deferred(mapped_column(LargeBinary))  # loaded only when needed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    models: Mapped[list["TrainedModel"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True)


class TrainedModel(Base):
    """A trained model with its test scores."""
    __tablename__ = "trained_models"
    __table_args__ = {"sqlite_autoincrement": True}
    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    target_col: Mapped[str] = mapped_column(String(200))
    metrics: Mapped[dict] = mapped_column(JSON)
    schema: Mapped[list] = mapped_column(JSON)  # the columns shown in the prediction form
    pipeline: Mapped[bytes] = deferred(mapped_column(LargeBinary))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    dataset: Mapped[Dataset] = relationship(back_populates="models")


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    visitor_id: Mapped[str] = mapped_column(ForeignKey("visitors.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("trained_models.id", ondelete="CASCADE"), index=True)
    inputs: Mapped[dict] = mapped_column(JSON)
    result: Mapped[str] = mapped_column(String(200))
    confidence: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ListCheck(Base):
    """One row per list of records checked at once. The list itself is not stored."""
    __tablename__ = "list_checks"
    id: Mapped[int] = mapped_column(primary_key=True)
    visitor_id: Mapped[str] = mapped_column(ForeignKey("visitors.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("trained_models.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(200))
    counts: Mapped[dict] = mapped_column(JSON)  # how many rows got each answer
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AiCall(Base):
    """One row per AI request, used to enforce the daily limits."""
    __tablename__ = "ai_calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    visitor_id: Mapped[str] = mapped_column(ForeignKey("visitors.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
