"""Shared API error responses."""

from typing import Literal

from fastapi import Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.config import settings


class ScoringError(Exception):
    def __init__(self, code: Literal["application_not_found", "model_unavailable"], message: str):
        super().__init__(message)
        self.code = code


async def handle_scoring_error(_request: Request, error: ScoringError) -> JSONResponse:
    return JSONResponse(
        status_code=settings.SCORING_ERROR_STATUS[error.code],
        content={"detail": str(error), "code": error.code},
    )


async def handle_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    return await request_validation_exception_handler(request, error)


api_exception_handlers = {
    RequestValidationError: handle_validation_error,
    ScoringError: handle_scoring_error,
}
