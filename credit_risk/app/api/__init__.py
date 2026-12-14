"""Register the versioned HTTP API routes."""

from fastapi import APIRouter

from app.api.scoring import router as scoring_router
from app.core.config import settings

api_router = APIRouter(prefix=settings.API_V1_PREFIX)
api_router.include_router(scoring_router)
