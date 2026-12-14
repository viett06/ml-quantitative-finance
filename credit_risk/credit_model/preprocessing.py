"""Turn raw application fields into the numeric matrix the model expects.

Every statistic (quantiles, medians, means, categories) is learned on the training set
only, stored in the artifact, and reused unchanged at serving time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

MIN_CATEGORY_COUNT = 50


@dataclass
class Preprocessor:
    numeric: list[str]
    categorical: list[str]
    missing_indicators: list[str]
    clip_low: dict[str, float] = field(default_factory=dict)
    clip_high: dict[str, float] = field(default_factory=dict)
    log_columns: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    # The most frequent category of each field is the baseline and gets no column: with every
    # category present the one-hot columns sum to 1, duplicate the bias and make XᵀX singular.
    reference: dict[str, str] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        numeric: list[str],
        categorical: list[str],
        missing_indicators: list[str],
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        skew_threshold: float = 2.0,
    ) -> Preprocessor:
        prep = cls(list(numeric), list(categorical), list(missing_indicators))
        values = train[numeric].apply(pd.to_numeric, errors="coerce")

        low, high = values.quantile(clip_quantiles[0]), values.quantile(clip_quantiles[1])
        # Rare-event counts (99.5% zeros) would become constant after clipping: keep their tail.
        high = high.where(high > low, values.max())
        prep.clip_low, prep.clip_high = low.to_dict(), high.to_dict()
        values = values.clip(lower=low, upper=high, axis=1)

        # Long right tails (money, counts) → log1p, only for columns that are never negative.
        skew = values.skew()
        prep.log_columns = [c for c in numeric if skew[c] > skew_threshold and values[c].min() >= 0]
        values[prep.log_columns] = np.log1p(values[prep.log_columns])

        prep.medians = values.median().to_dict()
        values = values.fillna(prep.medians)
        prep.means = values.mean().to_dict()
        prep.stds = values.std().replace(0, 1.0).to_dict()

        for col in categorical:
            counts = train[col].astype("string").value_counts()
            frequent = counts[counts >= MIN_CATEGORY_COUNT]
            prep.reference[col] = str(frequent.index[0])
            prep.categories[col] = sorted(v for v in frequent.index if v != prep.reference[col])
        return prep

    @property
    def feature_names(self) -> list[str]:
        names = list(self.numeric)
        names += [f"{c}__missing" for c in self.missing_indicators]
        names += [f"{c}={v}" for c in self.categorical for v in self.categories[c]]
        return names

    @property
    def source_of(self) -> list[str]:
        """The raw field each output column comes from (for grouping explanations)."""
        return (
            list(self.numeric)
            + list(self.missing_indicators)
            + [c for c in self.categorical for _ in self.categories[c]]
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        frame = frame.reindex(columns=self.numeric + self.categorical)  # absent fields → missing
        values = frame[self.numeric].apply(pd.to_numeric, errors="coerce").astype(float)

        indicators = values[self.missing_indicators].isna().astype(float).to_numpy()

        values = values.clip(lower=pd.Series(self.clip_low), upper=pd.Series(self.clip_high), axis=1)
        values[self.log_columns] = np.log1p(values[self.log_columns])
        values = values.fillna(self.medians)
        scaled = ((values - pd.Series(self.means)) / pd.Series(self.stds)).to_numpy()

        # The reference category, and unknown or rare ones, get all zeros (= the baseline).
        one_hot = [
            (frame[col].astype("string") == value).fillna(False).astype(float).to_numpy()[:, None]
            for col in self.categorical
            for value in self.categories[col]
        ]
        return np.hstack([scaled, indicators, *one_hot])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Preprocessor:
        return cls(**data)
