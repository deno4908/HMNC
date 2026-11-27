from __future__ import annotations

import numpy as np
import pandas as pd

from .data_prep import FEATURES

NEW_FEATURES = ["log_amount", "day_sin", "day_cos", "night_assumed", "mahalanobis_legitimate", "past_density_5min"]


class ZScore:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def fisher_scores(X, y):
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    a, b = X[y == 1], X[y == 0]
    return (a.mean(axis=0) - b.mean(axis=0)) ** 2 / (a.var(axis=0) + b.var(axis=0) + 1e-12)


def causal_density(times, past_times=(), window=300.0):
    """Number of transactions strictly in (t-window, t), per second.

    Equal-time records are excluded, so their arbitrary row ordering cannot
    create future information. Appending future records leaves old values equal.
    """
    times = np.asarray(times, dtype=float)
    context = np.sort(np.r_[np.asarray(past_times, dtype=float), times])
    return (np.searchsorted(context, times, side="left") - np.searchsorted(context, times - window, side="right")) / window


class FeatureBuilder:
    names = FEATURES + NEW_FEATURES

    def fit(self, train):
        normal = train.loc[train.Class == 0, [f"V{i}" for i in range(1, 29)]].to_numpy(dtype=float)
        self.normal_mean_ = normal.mean(axis=0)
        covariance = np.cov(normal, rowvar=False)
        self.ridge_ = 1e-6 * max(float(np.trace(covariance) / covariance.shape[0]), 1e-12)
        self.normal_precision_ = np.linalg.inv(covariance + self.ridge_ * np.eye(covariance.shape[0]))
        return self

    def transform(self, frame, past_times=()):
        original = frame[FEATURES].to_numpy(dtype=float)
        times = frame.Time.to_numpy(dtype=float)
        phase = times % 86400.0 / 86400.0
        delta = frame[[f"V{i}" for i in range(1, 29)]].to_numpy(dtype=float) - self.normal_mean_
        distance = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", delta, self.normal_precision_, delta), 0))
        new = np.column_stack([np.log1p(frame.Amount.to_numpy()), np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
                               (phase < 6 / 24).astype(float), distance, causal_density(times, past_times)])
        return np.column_stack([original, new])


def orient_columns(vectors):
    vectors = np.array(vectors, dtype=float, copy=True)
    for j in range(vectors.shape[1]):
        pivot = np.argmax(np.abs(vectors[:, j]))
        if vectors[pivot, j] < 0:
            vectors[:, j] *= -1
    return vectors


class PCA:
    """NumPy covariance eigendecomposition, sample covariance denominator n-1."""
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        self.covariance_ = centered.T @ centered / (len(X) - 1)
        values, vectors = np.linalg.eigh(self.covariance_)
        order = np.argsort(values)[::-1]
        self.eigenvalues_ = np.maximum(values[order], 0)
        self.components_ = orient_columns(vectors[:, order]).T
        self.explained_variance_ratio_ = self.eigenvalues_ / max(self.eigenvalues_.sum(), 1e-15)
        if self.n_components is None:
            self.n_components = X.shape[1]
        return self

    def transform(self, X, k=None):
        return (np.asarray(X) - self.mean_) @ self.components_[:k or self.n_components].T

    def inverse_transform(self, Z):
        return np.asarray(Z) @ self.components_[:np.asarray(Z).shape[1]] + self.mean_

    def anomaly_scores(self, X, k):
        z = self.transform(X, k)
        t2 = np.sum(z * z / np.maximum(self.eigenvalues_[:k], 1e-12), axis=1)
        residual = np.asarray(X) - self.inverse_transform(z)
        spe = np.sum(residual ** 2, axis=1)
        return t2, spe


class FisherLDA:
    def __init__(self, ridge=1e-6):
        self.ridge = ridge

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        neg, pos = X[y == 0], X[y == 1]
        self.m0_, self.m1_ = neg.mean(axis=0), pos.mean(axis=0)
        d0, d1 = neg - self.m0_, pos - self.m1_
        self.sw_ = d0.T @ d0 + d1.T @ d1
        mean = X.mean(axis=0)
        self.sb_ = len(neg) * np.outer(self.m0_ - mean, self.m0_ - mean) + len(pos) * np.outer(self.m1_ - mean, self.m1_ - mean)
        regularized = self.sw_ + self.ridge * np.eye(X.shape[1])
        values, vectors = np.linalg.eigh(regularized)
        invsqrt = (vectors / np.sqrt(np.maximum(values, 1e-15))) @ vectors.T
        eigenvalues, eigenvectors = np.linalg.eigh(invsqrt @ self.sb_ @ invsqrt)
        direction = invsqrt @ eigenvectors[:, np.argmax(eigenvalues)]
        direction /= np.linalg.norm(direction)
        if direction @ (self.m1_ - self.m0_) < 0:
            direction *= -1
        self.direction_ = direction
        self.eigenvalue_ = float(eigenvalues.max())
        return self

    def transform(self, X):
        return np.asarray(X) @ self.direction_[:, None]


def filtered_indices(X, y, count, correlation_limit=0.95):
    scores = fisher_scores(X, y)
    correlation = np.corrcoef(X, rowvar=False)
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        if all(abs(correlation[i, j]) < correlation_limit for j in kept):
            kept.append(int(i))
        if len(kept) == count:
            break
    return np.array(kept, dtype=int)


def feature_dictionary(scores):
    formulas = ["ln(1+Amount)", "sin(2*pi*(Time mod 86400)/86400)", "cos(2*pi*(Time mod 86400)/86400)",
                "1[(Time mod 86400)<21600]; assumes Time=0 at midnight", "sqrt((V-mu0)'(Sigma0+ridge*I)^-1(V-mu0))", "count(t-300<Time<t)/300"]
    meanings = ["Reduce amount skew", "Daily phase under stated midnight assumption", "Daily phase under stated midnight assumption", "Assumed first six hours of day", "Distance from legitimate training distribution", "Causal system transaction density, transactions/second"]
    return pd.DataFrame([dict(name=name, formula=formula, meaning=meaning, fisher=float(scores[len(FEATURES)+i])) for i, (name, formula, meaning) in enumerate(zip(NEW_FEATURES, formulas, meanings))])
