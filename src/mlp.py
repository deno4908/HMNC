from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .common import sigmoid


def stratified_batches(y, batch_size, rng):
    """Each row exactly once per epoch; each batch contains both classes.

    When positives are scarce, use fewer/larger batches rather than silently
    oversampling positives on top of class weighting.
    """
    negative, positive = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if not len(negative) or not len(positive):
        raise ValueError("Stratified mini-batches require both classes")
    count = min(max(1, int(np.ceil(len(y) / batch_size))), len(negative), len(positive))
    a, b = np.array_split(rng.permutation(negative), count), np.array_split(rng.permutation(positive), count)
    for i in rng.permutation(count):
        yield rng.permutation(np.r_[a[i], b[i]])


class MLP:
    def __init__(self, hidden=(32,), activation="relu", init="he", learning_rate=0.01,
                 optimizer="momentum", momentum=0.9, l2=1e-4, epochs=50,
                 batch_size=4096, patience=7, seed=0):
        self.hidden, self.activation, self.init = tuple(hidden), activation, init
        self.learning_rate, self.optimizer, self.momentum = learning_rate, optimizer, momentum
        self.l2, self.epochs, self.batch_size, self.patience, self.seed = l2, epochs, batch_size, patience, seed

    def initialize(self, input_size):
        rng = np.random.default_rng(self.seed)
        sizes = (input_size,) + self.hidden + (1,)
        self.weights_, self.biases_ = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            if self.init == "zero":
                w = np.zeros((fan_in, fan_out))
            elif self.init == "constant":
                w = np.full((fan_in, fan_out), 0.01)
            elif self.init == "xavier":
                w = rng.normal(0, np.sqrt(2 / (fan_in + fan_out)), (fan_in, fan_out))
            elif self.init == "he":
                w = rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out))
            else:
                raise ValueError(f"Unknown initialisation: {self.init}")
            self.weights_.append(w.astype(np.float64))
            self.biases_.append(np.zeros(fan_out))
        return self

    def _activate(self, z):
        if self.activation == "relu":
            return np.maximum(z, 0)
        if self.activation == "sigmoid":
            return sigmoid(z)
        if self.activation == "tanh":
            return np.tanh(z)
        raise ValueError(self.activation)

    def _derivative(self, z, a):
        if self.activation == "relu":
            return (z > 0).astype(float)
        if self.activation == "sigmoid":
            return a * (1 - a)
        return 1 - a * a

    def forward(self, X):
        activations, preactivations = [np.asarray(X, dtype=np.float64)], []
        for i, (w, b) in enumerate(zip(self.weights_, self.biases_)):
            z = activations[-1] @ w + b
            preactivations.append(z)
            activations.append(sigmoid(z) if i == len(self.weights_) - 1 else self._activate(z))
        return activations, preactivations

    def loss_grad(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        a, z = self.forward(X)
        loss = float(np.mean(sw[:, None] * (np.logaddexp(0, z[-1]) - y * z[-1])))
        loss += 0.5 * self.l2 * sum(float(np.sum(w*w)) for w in self.weights_)
        delta = sw[:, None] * (a[-1] - y) / len(y)
        dw, db = [None] * len(self.weights_), [None] * len(self.weights_)
        for layer in range(len(self.weights_) - 1, -1, -1):
            dw[layer] = a[layer].T @ delta + self.l2 * self.weights_[layer]
            db[layer] = delta.sum(axis=0)
            if layer:
                delta = (delta @ self.weights_[layer].T) * self._derivative(z[layer - 1], a[layer])
        return loss, dw, db

    def loss(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        _, z = self.forward(X)
        return float(np.mean(sw[:, None]*(np.logaddexp(0, z[-1])-y*z[-1]))) + 0.5*self.l2*sum(float(np.sum(w*w)) for w in self.weights_)

    def fit(self, X, y, sample_weight=None, validation=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.initialize(X.shape[1])
        vw, vb = [np.zeros_like(w) for w in self.weights_], [np.zeros_like(b) for b in self.biases_]
        rng = np.random.default_rng(self.seed)
        best, best_ap, stale, updates = None, -np.inf, 0, 0
        self.history_ = []
        class_weights = np.array([sw[y == c].mean() for c in (0, 1)])
        for epoch in range(self.epochs):
            for idx in stratified_batches(y, self.batch_size, rng):
                _, dw, db = self.loss_grad(X[idx], y[idx], sw[idx])
                for i in range(len(dw)):
                    if self.optimizer == "momentum":
                        vw[i] = self.momentum * vw[i] + dw[i]
                        vb[i] = self.momentum * vb[i] + db[i]
                        dw[i], db[i] = vw[i], vb[i]
                    elif self.optimizer != "sgd":
                        raise ValueError(self.optimizer)
                    self.weights_[i] -= self.learning_rate * dw[i]
                    self.biases_[i] -= self.learning_rate * db[i]
                updates += 1
            loss = self.loss(X, y, sw)
            row = {"epoch": epoch + 1, "updates": updates, "loss": loss}
            if not np.isfinite(loss):
                raise FloatingPointError("MLP loss is not finite; inspect learning rate")
            if validation is not None:
                vx, vy = validation
                row["val_ap"] = float(average_precision_score(vy, self.predict_proba(vx)))
                row["val_loss"] = self.loss(vx, vy, class_weights[np.asarray(vy, dtype=int)])
                if row["val_ap"] > best_ap + 1e-5:
                    best_ap, stale = row["val_ap"], 0
                    best = ([w.copy() for w in self.weights_], [b.copy() for b in self.biases_])
                else:
                    stale += 1
            self.history_.append(row)
            if self.patience and validation is not None and stale >= self.patience:
                break
        if self.patience and best is not None:
            self.weights_, self.biases_ = best
        return self

    def predict_proba(self, X):
        return self.forward(X)[0][-1].ravel()

    def gradient_check(self, X, y, sample_weight=None, epsilon=1e-5):
        _, dw, db = self.loss_grad(X, y, sample_weight)
        rows = []
        for label, blocks, gradients in [("W", self.weights_, dw), ("b", self.biases_, db)]:
            for layer, (block, analytic) in enumerate(zip(blocks, gradients)):
                numeric = np.empty_like(block)
                for idx in np.ndindex(block.shape):
                    original = block[idx]
                    block[idx] = original + epsilon
                    plus = self.loss_grad(X, y, sample_weight)[0]
                    block[idx] = original - epsilon
                    minus = self.loss_grad(X, y, sample_weight)[0]
                    block[idx] = original
                    numeric[idx] = (plus - minus) / (2 * epsilon)
                error = np.linalg.norm(analytic - numeric) / max(np.linalg.norm(analytic) + np.linalg.norm(numeric), 1e-12)
                rows.append({"parameter": f"{label}{layer+1}", "relative_error": float(error), "passed": bool(error <= 1e-6)})
        return rows
