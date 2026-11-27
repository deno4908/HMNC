from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    group: int
    smoke: bool = False
    aux_size: int = 20000
    epochs: int = 50
    batch_size: int = 4096
    patience: int = 7
    repeats: int = 5
    bootstrap: int = 1000
    threads: int = 4
    l2: float = 1e-4

    @property
    def seed(self):
        return 2026 + self.group

    def rng(self, stream=0):
        return np.random.default_rng(np.random.SeedSequence([self.seed, stream]))

    def child_seed(self, stream=0):
        return int(np.random.SeedSequence([self.seed, stream]).generate_state(1)[0])

    def to_dict(self):
        return {**asdict(self), "seed": self.seed}


def sigmoid(z):
    z=np.asarray(z,dtype=np.float64)
    result=np.empty_like(z)
    positive=z>=0
    result[positive]=1.0/(1.0+np.exp(-z[positive]))
    exp_z=np.exp(z[~positive])
    result[~positive]=exp_z/(1.0+exp_z)
    return result


def balanced_weights(y):
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Training requires both classes.")
    return len(y) / (2.0 * counts[y])


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(obj):
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True).encode()).hexdigest()


def environment():
    packages = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl", "python-docx", "python-pptx", "reportlab"]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(), "packages": packages}


def stratified_subset(y, size, rng):
    y = np.asarray(y)
    if len(y) <= size:
        return np.arange(len(y))
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    npos = max(3, min(len(positive), int(round(size * len(positive) / len(y)))))
    nneg = min(len(negative), size - npos)
    return np.sort(np.r_[rng.choice(positive, npos, replace=False), rng.choice(negative, nneg, replace=False)])
