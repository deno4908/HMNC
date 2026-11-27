from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import sha256

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


@dataclass
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    audit: dict


def prepare_data(path: str | Path) -> Splits:
    df = pd.read_csv(path)
    expected = FEATURES + ["Class"]
    if set(df.columns) != set(expected):
        raise ValueError(f"Expected the original 31 columns; got {list(df.columns)}")
    df = df[expected].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Unexpected missing/infinite values: inspect source; do not fit an imputer on all data.")
    if not set(df.Class.unique()).issubset({0, 1}) or df.Class.nunique() != 2:
        raise ValueError("Class must be binary 0/1 and contain both classes.")
    if (df.Amount < 0).any():
        raise ValueError("Unexpected negative transaction amount.")
    raw_n, raw_pos = len(df), int(df.Class.sum())
    df["source_row"] = np.arange(raw_n)
    duplicate = df.duplicated(subset=expected, keep="first")
    removed = df.loc[duplicate]
    df = df.loc[~duplicate].sort_values(["Time", "source_row"], kind="stable").reset_index(drop=True)
    df.Class = df.Class.astype(int)
    a, b = int(0.6 * len(df)), int(0.8 * len(df))
    parts = [df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()]
    audit = {"source_file": str(Path(path).resolve()), "source_sha256": sha256(path), "source_bytes": Path(path).stat().st_size,
             "raw_rows": raw_n, "raw_fraud": raw_pos, "missing_values": 0,
             "duplicates_removed": int(duplicate.sum()), "duplicates_fraud_removed": int(removed.Class.sum()),
             "clean_rows": len(df), "clean_fraud": int(df.Class.sum()), "split_policy": "stable Time/source_row order, floor(0.6n), floor(0.8n)",
             "splits": []}
    hashes = []
    for name, part in zip(["train", "validation", "test"], parts):
        if part.Class.nunique() != 2:
            raise ValueError(f"{name} has fewer than two classes")
        hashes.append(set(pd.util.hash_pandas_object(part[expected], index=False).tolist()))
        audit["splits"].append({"split": name, "n": len(part), "fraud": int(part.Class.sum()), "fraud_rate": float(part.Class.mean()), "time_min": float(part.Time.min()), "time_max": float(part.Time.max())})
    assert all(not hashes[i].intersection(hashes[j]) for i in range(3) for j in range(i))
    assert parts[0].Time.max() <= parts[1].Time.min() <= parts[1].Time.max() <= parts[2].Time.min()
    return Splits(*parts, audit)


def data_dictionary():
    rows = [dict(name="Time", meaning="Seconds since first transaction; absolute midnight is unknown", unit="second", dtype="float64", scale="interval")]
    rows += [dict(name=f"V{i}", meaning=f"Anonymised principal component {i}; original semantic meaning unavailable", unit="anonymised", dtype="float64", scale="interval") for i in range(1, 29)]
    rows += [dict(name="Amount", meaning="Transaction amount; currency unit is not specified in original schema", unit="dataset monetary unit", dtype="float64", scale="ratio"), dict(name="Class", meaning="0 legitimate, 1 fraud", unit="none", dtype="int", scale="nominal")]
    return pd.DataFrame(rows)
