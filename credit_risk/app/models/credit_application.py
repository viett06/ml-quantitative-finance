from sqlalchemy import Float, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import BaseModel, JsonDocument


class CreditApplication(BaseModel):
    """Một hồ sơ vay đã được chấm điểm: dữ liệu đầu vào, PD, quyết định và lý do.

    Lưu nguyên đầu vào để tái lập kết quả, kiểm toán và đo drift so với dữ liệu train.
    Không lưu thông tin định danh cá nhân.
    """

    __tablename__ = "credit_applications"
    __table_args__ = (
        Index(None, "created_at"),
        Index(None, "decision"),
        Index(None, "model_version_id"),
    )

    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    applicant: Mapped[dict] = mapped_column(JsonDocument)
    pd: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(16))
    reasons: Mapped[dict] = mapped_column(JsonDocument)
