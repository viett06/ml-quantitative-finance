"""Shared audit fields and soft-delete behavior for mapped records."""

from datetime import datetime

from sqlalchemy import JSON, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy_easy_softdelete.mixin import generate_soft_delete_mixin_class

from app.db.base import Base

# JSONB on PostgreSQL (indexable, compact); plain JSON elsewhere so tests can run on SQLite.
JsonDocument = JSON().with_variant(JSONB(), "postgresql")


class SoftDeleteMixin(generate_soft_delete_mixin_class()):  # type: ignore[misc]
    deleted_at: Mapped[datetime | None]

    def soft_delete(self) -> None:
        if self.deleted_at is None:
            self.delete()

    def restore(self) -> None:
        self.undelete()


class BaseModel(SoftDeleteMixin, Base):
    __abstract__ = True

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
