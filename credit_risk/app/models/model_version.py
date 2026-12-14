from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, String, UniqueConstraint, true
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import BaseModel, JsonDocument


class ModelVersion(BaseModel):
    """Một phiên bản model đã triển khai; mỗi hồ sơ được chấm điểm ghi lại phiên bản đã dùng."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("code"),)

    code: Mapped[str] = mapped_column(String(80))
    algorithm: Mapped[str] = mapped_column(String(200))
    threshold: Mapped[float] = mapped_column(Float)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Chỉ số đánh giá lúc train (AUC, KS, lợi nhuận...) để đối chiếu khi theo dõi model.
    metrics: Mapped[dict] = mapped_column(JsonDocument)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=true())
