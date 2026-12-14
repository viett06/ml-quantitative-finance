"""Application configuration and typed environment settings."""

from http import HTTPStatus
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCORING_ERROR_STATUS = {
    "application_not_found": HTTPStatus.NOT_FOUND,
    "model_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
}


class Settings(BaseSettings):
    DB_USER: str
    DB_PASSWORD: SecretStr
    DB_HOST: str
    DB_PORT: int
    DB_NAME: str

    DATABASE_URL: SecretStr | None = None
    PROJECT_NAME: str = "Credit Risk Scoring"
    API_V1_PREFIX: str = "/api/v1"
    SCORING_PREFIX: str = "/scoring"
    SCORING_TAG: str = "Credit scoring"
    SCORING_CACHE_CONTROL: str = "no-store"
    SCORING_ERROR_STATUS: dict[str, HTTPStatus] = Field(default_factory=DEFAULT_SCORING_ERROR_STATUS.copy)

    # Folder holding model.json written by `python -m credit_model.train`.
    MODEL_DIR: Path = PROJECT_ROOT / "artifacts" / "credit_lr_v1"
    # PD between threshold and threshold + band goes to a credit officer instead of auto-decline.
    REVIEW_BAND: float = Field(default=0.05, ge=0, le=0.5)
    # Drift is measured on the most recent scored applications against the training distribution.
    DRIFT_WINDOW: int = Field(default=500, ge=10, le=100_000)
    DRIFT_MIN_SAMPLES: int = Field(default=30, ge=1)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    @field_validator("SCORING_ERROR_STATUS")
    @classmethod
    def merge_scoring_error_status(cls, overrides: dict[str, HTTPStatus]) -> dict[str, HTTPStatus]:
        return DEFAULT_SCORING_ERROR_STATUS | overrides

    @property
    def SQLALCHEMY_DATABASE_URI(self) -> URL:
        if self.DATABASE_URL is not None:
            return make_url(self.DATABASE_URL.get_secret_value())

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.DB_USER,
            password=self.DB_PASSWORD.get_secret_value(),
            host=self.DB_HOST,
            port=self.DB_PORT,
            database=self.DB_NAME,
        )


settings = Settings()


def get_settings() -> Settings:
    return settings
