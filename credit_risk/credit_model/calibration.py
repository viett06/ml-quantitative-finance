"""Platt scaling: map raw model probabilities to calibrated PDs, PD = σ(a · logit(p) + c).

Only two parameters, so Newton's method solves it exactly in a few steps:
    θ ← θ − H⁻¹ g,   g = Zᵀ(q − y),   H = Zᵀ diag(q(1 − q)) Z,   Z = [logit(p), 1]
"""

from __future__ import annotations

import numpy as np

from credit_model.logistic_regression import logit, sigmoid


def fit_platt(raw_p: np.ndarray, y: np.ndarray, iterations: int = 50, tol: float = 1e-10) -> dict[str, float]:
    Z = np.column_stack([logit(raw_p), np.ones(len(raw_p))])
    theta = np.array([1.0, 0.0])  # start from "no change"
    for _ in range(iterations):
        q = sigmoid(Z @ theta)
        gradient = Z.T @ (q - y)
        hessian = (Z * (q * (1 - q))[:, None]).T @ Z
        step = np.linalg.solve(hessian, gradient)
        theta -= step
        if np.max(np.abs(step)) < tol:
            break
    return {"a": float(theta[0]), "c": float(theta[1])}


def apply_platt(raw_p: np.ndarray, calibration: dict[str, float]) -> np.ndarray:
    return sigmoid(calibration["a"] * logit(raw_p) + calibration["c"])
