"""The deployable bundle: preprocessing + NumPy logistic regression + calibration + decision policy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from credit_model.calibration import apply_platt
from credit_model.logistic_regression import LogisticRegressionGD
from credit_model.preprocessing import Preprocessor

ARTIFACT_FILE = "model.json"


@dataclass
class CreditScoringModel:
    version: str
    preprocessor: Preprocessor
    classifier: LogisticRegressionGD
    # Platt scaling learned on the validation period: PD = σ(a · logit(p) + c).
    calibration: dict[str, float]
    # Approve below this calibrated PD (chosen on validation to maximise realised profit).
    threshold: float
    metadata: dict = field(default_factory=dict)

    # ---- scoring ----------------------------------------------------------
    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.classifier.predict_proba(self.preprocessor.transform(frame))
        return apply_platt(raw, self.calibration)

    def explain(self, frame: pd.DataFrame, top: int = 3) -> list[dict]:
        """Per-applicant reason codes from the linear model.

        In standardized space each column adds w_j · x_j to the log-odds, measured against
        an average applicant (x = 0). One-hot and missing-flag columns are summed back into
        the raw field they came from.
        """
        X = self.preprocessor.transform(frame)
        contributions = X * self.classifier.w
        sources = self.preprocessor.source_of
        meaningful_when_missing = set(self.preprocessor.missing_indicators)
        result = []
        for row, (_, raw) in zip(contributions, frame.reindex(columns=self.input_fields).iterrows()):
            per_field = pd.Series(row).groupby(sources).sum()
            # A blank field filled with the train median says nothing about this applicant, unless
            # being blank is itself informative (e.g. "never delinquent"), which has a missing flag.
            blank = [f for f in per_field.index if pd.isna(raw.get(f)) and f not in meaningful_when_missing]
            per_field = per_field.drop(blank)
            per_field = per_field[per_field.abs() > 1e-9].sort_values()
            result.append({
                "increase_risk": [_reason(name, value, raw) for name, value in per_field[::-1].head(top).items() if value > 0],
                "decrease_risk": [_reason(name, value, raw) for name, value in per_field.head(top).items() if value < 0],
            })
        return result

    def decide(self, pd_value: float, review_band: float) -> str:
        if pd_value < self.threshold:
            return "approve"
        if pd_value < self.threshold + review_band:
            return "review"
        return "decline"

    @property
    def input_fields(self) -> list[str]:
        return self.preprocessor.numeric + self.preprocessor.categorical

    # ---- persistence ------------------------------------------------------
    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "preprocessor": self.preprocessor.to_dict(),
            "classifier": self.classifier.to_dict(),
            "calibration": self.calibration,
            "threshold": self.threshold,
            "metadata": self.metadata,
        }
        path = directory / ARTIFACT_FILE
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=float))
        return path

    @classmethod
    def load(cls, directory: Path) -> CreditScoringModel:
        payload = json.loads((Path(directory) / ARTIFACT_FILE).read_text())
        return cls(
            version=payload["version"],
            preprocessor=Preprocessor.from_dict(payload["preprocessor"]),
            classifier=LogisticRegressionGD.from_dict(payload["classifier"]),
            calibration=payload["calibration"],
            threshold=payload["threshold"],
            metadata=payload["metadata"],
        )


def _reason(name: str, contribution: float, raw: pd.Series) -> dict:
    value = raw.get(name)
    return {
        "feature": name,
        "value": None if value is None or pd.isna(value) else (value if isinstance(value, str) else float(value)),
        "contribution": round(float(contribution), 4),
    }
