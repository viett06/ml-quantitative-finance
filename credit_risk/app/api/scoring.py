from typing import Annotated

from fastapi import APIRouter, Query, Response, status

from app.core.config import settings
from app.core.dependencies import DbSession, ScoringModel
from app.schema.scoring import (
    ApplicationDetail, ApplicationIn, ApplicationPage, Decision, DriftReport, FieldInfo, ModelInfo, ScoreResult,
)
from app.services.scoring import (
    application_detail, delete_application, drift_report, input_fields, list_applications, model_info,
    score_application,
)

router = APIRouter(prefix=settings.SCORING_PREFIX, tags=[settings.SCORING_TAG])


@router.post("/applications", response_model=ScoreResult, status_code=status.HTTP_201_CREATED)
def scoring_create(application: ApplicationIn, db: DbSession, model: ScoringModel, response: Response):
    # Mỗi lần chấm điểm là một bản ghi mới (kiểm toán được), không cache.
    response.headers["Cache-Control"] = settings.SCORING_CACHE_CONTROL
    return score_application(db, model, application)


@router.get("/applications", response_model=ApplicationPage)
def scoring_list(
    db: DbSession,
    model: ScoringModel,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    decision: Decision | None = None,
):
    return list_applications(db, model, limit, offset, decision)


@router.get("/applications/{application_id}", response_model=ApplicationDetail)
def scoring_detail(application_id: int, db: DbSession, model: ScoringModel):
    return application_detail(db, model, application_id)


@router.delete("/applications/{application_id}", status_code=status.HTTP_204_NO_CONTENT)
def scoring_delete(application_id: int, db: DbSession):
    delete_application(db, application_id)


@router.get("/model", response_model=ModelInfo)
def scoring_model(model: ScoringModel):
    return model_info(model)


@router.get("/model/fields", response_model=list[FieldInfo])
def scoring_fields(model: ScoringModel):
    # Form nhập liệu ở frontend dựng từ danh sách này: tên trường, mô tả, giá trị mặc định.
    return input_fields(model)


@router.get("/monitoring/drift", response_model=DriftReport)
def scoring_drift(db: DbSession, model: ScoringModel):
    return drift_report(db, model)
