"""Load the trained model artifact once per process."""

from functools import lru_cache

from app.core.config import settings
from app.core.errors import ScoringError
from credit_model import CreditScoringModel
from credit_model.model import ARTIFACT_FILE


@lru_cache(maxsize=1)
def _load() -> CreditScoringModel:
    return CreditScoringModel.load(settings.MODEL_DIR)


def get_scoring_model() -> CreditScoringModel:
    if not (settings.MODEL_DIR / ARTIFACT_FILE).exists():
        raise ScoringError("model_unavailable", f"Model artifact not found in {settings.MODEL_DIR}")
    return _load()
