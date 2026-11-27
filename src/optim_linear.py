from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .common import balanced_weights, sigmoid


def logistic_loss_grad(X, y, w, b, sample_weight=None, l2=0.0):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    z = X @ w + b
    loss = np.mean(weights * (np.logaddexp(0, z) - y * z)) + 0.5 * l2 * np.dot(w, w)
    delta = weights * (sigmoid(z) - y)
    return float(loss), X.T @ delta / len(y) + l2 * w, float(delta.mean())


class LogisticGD:
    """J = mean(a_i * BCE_i) + lambda/2 ||w||^2; bias is unpenalised.

    Mini-batch gradients retain globally defined a_i, rather than rescaling
    weights to sum to batch size. This estimates the stated full-data objective.
    """
    def __init__(self, optimizer="momentum", learning_rate=0.1, epochs=50, batch_size=4096,
                 momentum=0.9, l2=1e-4, seed=0, patience=0):
        self.optimizer, self.learning_rate, self.epochs = optimizer, learning_rate, epochs
        self.batch_size, self.momentum, self.l2 = batch_size, momentum, l2
        self.seed, self.patience = seed, patience

    def fit(self, X, y, sample_weight=None, validation=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.w_ = np.zeros(X.shape[1])
        self.b_ = 0.0
        vw, vb = np.zeros_like(self.w_), 0.0
        rng = np.random.default_rng(self.seed)
        best_ap, stale, best, updates = -np.inf, 0, None, 0
        self.history_ = []
        size = {"gd": len(y), "sgd": 1, "mini_batch": self.batch_size, "momentum": self.batch_size}.get(self.optimizer)
        if size is None:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")
        for epoch in range(self.epochs):
            indices = np.arange(len(y)) if self.optimizer == "gd" else rng.permutation(len(y))
            for start in range(0, len(y), size):
                idx = indices[start:start + size]
                _, dw, db = logistic_loss_grad(X[idx], y[idx], self.w_, self.b_, weights[idx], self.l2)
                if self.optimizer == "momentum":
                    vw, vb = self.momentum * vw + dw, self.momentum * vb + db
                    dw, db = vw, vb
                self.w_ -= self.learning_rate * dw
                self.b_ -= self.learning_rate * db
                updates += 1
                if not np.isfinite(self.w_).all() or np.max(np.abs(self.w_)) > 1e12:
                    break
            loss, _, _ = logistic_loss_grad(X, y, self.w_, self.b_, weights, self.l2)
            row = {"epoch": epoch + 1, "updates": updates, "loss": loss}
            if validation is not None:
                vx, vy = validation
                row["val_ap"] = float(average_precision_score(vy, self.predict_proba(vx)))
                row["val_loss"] = logistic_loss_grad(vx, vy, self.w_, self.b_, balanced_weights(vy), self.l2)[0]
                if row["val_ap"] > best_ap + 1e-5:
                    best_ap, stale, best = row["val_ap"], 0, (self.w_.copy(), self.b_)
                else:
                    stale += 1
            self.history_.append(row)
            if not np.isfinite(loss) or loss > 1e12 or (self.patience and stale >= self.patience):
                break
        if self.patience and best is not None:
            self.w_, self.b_ = best
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.w_ + self.b_

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))


def gradient_check(X, y, w, b, weights=None, l2=0.0, epsilon=1e-5):
    _, dw, db = logistic_loss_grad(X, y, w, b, weights, l2)
    analytic = np.r_[dw, db]
    params = np.r_[w, b]
    numeric = np.zeros_like(params)
    for i in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[i] += epsilon
        minus[i] -= epsilon
        numeric[i] = (logistic_loss_grad(X, y, plus[:-1], plus[-1], weights, l2)[0] - logistic_loss_grad(X, y, minus[:-1], minus[-1], weights, l2)[0]) / (2 * epsilon)
    error = np.linalg.norm(analytic - numeric) / max(np.linalg.norm(analytic) + np.linalg.norm(numeric), 1e-12)
    return {"relative_error": float(error), "analytic": analytic, "numeric": numeric, "passed": bool(error <= 1e-6)}
