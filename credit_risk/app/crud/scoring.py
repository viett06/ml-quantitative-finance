"""Store and read model versions and scored applications."""

from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import CreditApplication, ModelVersion


def model_version_by_code(db: Session, code: str) -> ModelVersion | None:
    return db.scalar(select(ModelVersion).where(ModelVersion.code == code))


def create_model_version(
    db: Session, code: str, algorithm: str, threshold: float, trained_at: datetime | None, metrics: dict
) -> ModelVersion:
    version = ModelVersion(code=code, algorithm=algorithm, threshold=threshold, trained_at=trained_at, metrics=metrics)
    db.add(version)
    db.flush()
    return version


def create_application(
    db: Session, model_version_id: int, applicant: dict, pd: float, decision: str, reasons: dict
) -> CreditApplication:
    application = CreditApplication(
        model_version_id=model_version_id, applicant=applicant, pd=pd, decision=decision, reasons=reasons
    )
    db.add(application)
    db.flush()
    return application


def application_by_id(db: Session, application_id: int) -> CreditApplication | None:
    return db.scalar(select(CreditApplication).where(CreditApplication.id == application_id))


def list_applications(db: Session, limit: int, offset: int, decision: str | None = None):
    query = select(CreditApplication)
    if decision is not None:
        query = query.where(CreditApplication.decision == decision)
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    items = db.scalars(query.order_by(CreditApplication.id.desc()).limit(limit).offset(offset)).all()
    return total, items


def recent_applicants(db: Session, model_version_id: int, limit: int) -> list[tuple[dict, float]]:
    rows = db.execute(
        select(CreditApplication.applicant, CreditApplication.pd)
        .where(CreditApplication.model_version_id == model_version_id)
        .order_by(CreditApplication.id.desc())
        .limit(limit)
    )
    return [(applicant, pd) for applicant, pd in rows]


def version_codes(db: Session, ids: set[int]) -> dict[int, str]:
    rows = db.execute(select(ModelVersion.id, ModelVersion.code).where(ModelVersion.id.in_(ids)))
    return dict(rows.all())
