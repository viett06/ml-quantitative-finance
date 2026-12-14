"""Score applications with the loaded model, store them, and report model quality and drift."""

from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.errors import ScoringError
from app.crud import scoring as store
from app.models import CreditApplication, ModelVersion
from app.schema.scoring import (
    ApplicationDetail, ApplicationIn, ApplicationPage, DriftReport, FeatureDrift, FieldInfo, ModelInfo, ScoreResult,
)
from credit_model import CreditScoringModel, metrics


def model_version(db: Session, model: CreditScoringModel) -> ModelVersion:
    """The database row for the loaded artifact, created the first time it scores."""
    found = store.model_version_by_code(db, model.version)
    if found is not None:
        return found
    md = model.metadata
    try:
        with db.begin_nested():
            return store.create_model_version(
                db,
                code=model.version,
                algorithm=md.get("algorithm", ""),
                threshold=model.threshold,
                trained_at=datetime.fromisoformat(md["trained_at"]) if md.get("trained_at") else None,
                metrics={"evaluation": md.get("evaluation"), "business_test": md.get("business_test")},
            )
    except IntegrityError:  # another request registered it first
        return store.model_version_by_code(db, model.version)


def score_application(db: Session, model: CreditScoringModel, application: ApplicationIn) -> ScoreResult:
    applicant = application.model_dump()
    frame = pd.DataFrame([applicant])
    pd_value = float(model.predict_pd(frame)[0])
    reasons = model.explain(frame)[0]
    decision = model.decide(pd_value, settings.REVIEW_BAND)

    version = model_version(db, model)
    record = store.create_application(db, version.id, applicant, pd_value, decision, reasons)
    db.commit()
    db.refresh(record)
    return _result(record, version.code, model)


def application_detail(db: Session, model: CreditScoringModel, application_id: int) -> ApplicationDetail:
    record = _get(db, application_id)
    code = store.version_codes(db, {record.model_version_id})[record.model_version_id]
    return ApplicationDetail(**_result(record, code, model).model_dump(), applicant=record.applicant)


def list_applications(
    db: Session, model: CreditScoringModel, limit: int, offset: int, decision: str | None
) -> ApplicationPage:
    total, records = store.list_applications(db, limit, offset, decision)
    codes = store.version_codes(db, {r.model_version_id for r in records}) if records else {}
    return ApplicationPage(total=total, items=[_result(r, codes[r.model_version_id], model) for r in records])


def delete_application(db: Session, application_id: int) -> None:
    _get(db, application_id).soft_delete()
    db.commit()


def model_info(model: CreditScoringModel) -> ModelInfo:
    md = model.metadata
    test = md["evaluation"]["test"]["calibrated"]
    return ModelInfo(
        version=model.version,
        algorithm=md["algorithm"],
        scope=md["scope"],
        trained_at=md["trained_at"],
        threshold=model.threshold,
        review_band=settings.REVIEW_BAND,
        test_auc=test["auc"],
        test_ks=test["ks"],
        benchmark_sub_grade_auc=md["benchmark_sub_grade_auc"]["test"],
        challenger_gbm_auc=md["challenger_gbm_auc"]["test"],
        test_default_rate=test["default_rate"],
        profit_by_approval_rate=md["profit_by_approval_rate_test"],
        calibration=md["calibration_test"],
        top_weights=md["top_weights"],
    )


def input_fields(model: CreditScoringModel) -> list[FieldInfo]:
    prep = model.preprocessor
    fields = []
    for name, spec in ApplicationIn.model_fields.items():
        categorical = name in prep.categorical
        default = None
        if not categorical:
            median = prep.medians[name]
            default = round(float(np.expm1(median) if name in prep.log_columns else median), 2)
        options = None
        if categorical:
            options = list(spec.annotation.__args__)
        fields.append(FieldInfo(
            name=name, kind="categorical" if categorical else "numeric", required=spec.is_required(),
            description=spec.description, default=default, options=options,
        ))
    return fields


def drift_report(db: Session, model: CreditScoringModel) -> DriftReport:
    """PSI of recent applications against the training distribution, for the PD and top features."""
    version = store.model_version_by_code(db, model.version)
    rows = store.recent_applicants(db, version.id, settings.DRIFT_WINDOW) if version else []
    if len(rows) < settings.DRIFT_MIN_SAMPLES:
        return DriftReport(status="insufficient_data", window=settings.DRIFT_WINDOW, samples=len(rows), features=[])

    recent = pd.DataFrame([applicant for applicant, _ in rows]).reindex(columns=model.input_fields)
    recent["pd"] = [pd_value for _, pd_value in rows]
    features = []
    for name, ref in model.metadata["monitoring_reference"].items():
        values = pd.to_numeric(recent[name], errors="coerce").to_numpy(dtype=float)
        score = metrics.psi(ref["shares"], metrics.bin_shares(values, ref["edges"]))
        status = "stable" if score < 0.1 else "watch" if score < 0.25 else "shifted"
        features.append(FeatureDrift(feature=name, psi=round(score, 4), status=status))
    features.sort(key=lambda f: f.psi, reverse=True)
    return DriftReport(status="ok", window=settings.DRIFT_WINDOW, samples=len(rows), features=features)


def _get(db: Session, application_id: int) -> CreditApplication:
    record = store.application_by_id(db, application_id)
    if record is None:
        raise ScoringError("application_not_found", f"Application {application_id} not found")
    return record


def _result(record: CreditApplication, version_code: str, model: CreditScoringModel) -> ScoreResult:
    return ScoreResult(
        id=record.id,
        created_at=record.created_at,
        model_version=version_code,
        pd=record.pd,
        decision=record.decision,
        threshold=model.threshold,
        review_band=settings.REVIEW_BAND,
        reasons=record.reasons,
    )
