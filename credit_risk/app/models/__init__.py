"""Mapped tables for credit scoring."""

from app.models.credit_application import CreditApplication
from app.models.model_version import ModelVersion

__all__ = [
    "CreditApplication",
    "ModelVersion",
]
