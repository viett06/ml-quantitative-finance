"""Evaluation and monitoring metrics in NumPy, so the API can compute them without scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Probability that a random defaulter scores higher than a random good payer (Mann–Whitney U)."""
    y = np.asarray(y)
    ranks = pd.Series(score).rank(method="average").to_numpy()
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def gini(y: np.ndarray, score: np.ndarray) -> float:
    return 2 * roc_auc(y, score) - 1


def ks_statistic(y: np.ndarray, score: np.ndarray) -> float:
    """Largest gap between the cumulative score distributions of defaulters and good payers."""
    order = np.argsort(score)
    y_sorted = np.asarray(y)[order]
    cum_bad = np.cumsum(y_sorted) / y_sorted.sum()
    cum_good = np.cumsum(1 - y_sorted) / (1 - y_sorted).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision–recall curve (step-wise)."""
    order = np.argsort(-np.asarray(score))
    y_sorted = np.asarray(y)[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / y_sorted.sum())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD against the observed default rate in each PD decile."""
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return table.reset_index(drop=True)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index between two bin-share vectors: < 0.1 stable, 0.1–0.25 watch, > 0.25 shifted."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bin_shares(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Share of values in each bin defined by inner edges; missing values get their own last bin."""
    values = np.asarray(values, dtype=float)
    missing = np.isnan(values)
    counts = np.bincount(np.searchsorted(edges, values[~missing], side="right"), minlength=len(edges) + 1)
    shares = np.append(counts, missing.sum()).astype(float)
    return shares / max(len(values), 1)
