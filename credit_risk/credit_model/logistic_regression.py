"""Logistic Regression written with NumPy only.

    z = Xw + b,   p = σ(z) = 1 / (1 + e^(−z))
    J(w, b) = −(1/m) Σ [y log p + (1 − y) log(1 − p)] + (λ/2) ‖w‖²
    ∂J/∂w = (1/m) Xᵀ(p − y) + λw,   ∂J/∂b = (1/m) Σ (p − y)

The bias b is not regularized, which matches scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Never calls exp on a large positive number, so it cannot overflow.
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class LogisticRegressionGD:
    learning_rate: float = 1.0
    l2: float = 1e-4
    epochs: int = 150
    batch_size: int = 4096
    lr_decay: float = 0.02
    # Early stopping on validation loss. Off by default: when the default rate drifts between
    # periods, validation loss rises even while the model still improves its ranking.
    patience: int | None = None
    seed: int = 42
    w: np.ndarray | None = None
    b: float = 0.0
    history: list[dict] = field(default_factory=list)

    # ---- math -------------------------------------------------------------
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, b: float | None = None) -> float:
        w = self.w if w is None else w
        b = self.b if b is None else b
        p = np.clip(sigmoid(X @ w + b), EPS, 1 - EPS)
        bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float(bce + 0.5 * self.l2 * w @ w)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
        error = sigmoid(X @ w + b) - y
        return X.T @ error / len(y) + self.l2 * w, float(error.mean())

    # ---- training ---------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None) -> LogisticRegressionGD:
        rng = np.random.default_rng(self.seed)
        m, n = X.shape
        self.w = np.zeros(n)
        # Start the bias at the log-odds of the base rate: the "no features" answer.
        self.b = float(logit(np.array([y.mean()]))[0])
        self.history = []
        best = (np.inf, self.w.copy(), self.b)
        bad_epochs = 0

        for epoch in range(self.epochs):
            lr = self.learning_rate / (1 + self.lr_decay * epoch)
            order = rng.permutation(m)
            for start in range(0, m, self.batch_size):
                idx = order[start:start + self.batch_size]
                dw, db = self.gradient(X[idx], y[idx], self.w, self.b)
                self.w -= lr * dw
                self.b -= lr * db

            record = {"epoch": epoch + 1, "lr": lr, "train_loss": self.loss(X, y)}
            if X_val is not None:
                record["val_loss"] = self.loss(X_val, y_val)
            if X_val is not None and self.patience:
                if record["val_loss"] < best[0] - 1e-6:
                    best, bad_epochs = (record["val_loss"], self.w.copy(), self.b), 0
                else:
                    bad_epochs += 1
            self.history.append(record)
            if X_val is not None and self.patience and bad_epochs >= self.patience:
                break

        if X_val is not None and self.patience:  # keep the weights with the lowest validation loss
            _, self.w, self.b = best
        return self

    # ---- verification -----------------------------------------------------
    def gradient_check(self, X: np.ndarray, y: np.ndarray, eps: float = 1e-6, seed: int = 0) -> float:
        """Compare the analytic gradient with central finite differences at a random point.

        Returns the relative error ‖g_analytic − g_numeric‖ / (‖g_analytic‖ + ‖g_numeric‖);
        values below ~1e-7 mean the derivation and the code agree.
        """
        rng = np.random.default_rng(seed)
        w, b = rng.normal(0, 0.1, X.shape[1]), float(rng.normal(0, 0.1))
        dw, db = self.gradient(X, y, w, b)
        analytic = np.append(dw, db)

        numeric = np.zeros_like(analytic)
        for j in range(len(analytic)):
            step = np.zeros_like(analytic)
            step[j] = eps
            plus = self.loss(X, y, w + step[:-1], b + step[-1])
            minus = self.loss(X, y, w - step[:-1], b - step[-1])
            numeric[j] = (plus - minus) / (2 * eps)
        return float(np.linalg.norm(analytic - numeric) / (np.linalg.norm(analytic) + np.linalg.norm(numeric)))

    # ---- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        return {"l2": self.l2, "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, data: dict) -> LogisticRegressionGD:
        return cls(l2=data["l2"], w=np.asarray(data["w"], dtype=float), b=float(data["b"]))
