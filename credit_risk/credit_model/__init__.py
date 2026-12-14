"""Core credit scoring model: preprocessing, NumPy logistic regression, metrics and the deployable bundle."""

from credit_model import metrics
from credit_model.model import CreditScoringModel

__all__ = ["CreditScoringModel", "metrics"]
