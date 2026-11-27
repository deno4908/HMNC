"""Download original OpenML 1597 ARFF and convert it to the canonical CSV.

Source: https://www.openml.org/d/1597 (ULB/Worldline). No credentials needed.
Raw data is not included in the submission archive.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request

import pandas as pd
from scipy.io import arff


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(destination=None):
    root = Path(destination or Path(__file__).resolve().parent)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "creditcard.csv"
    if target.exists():
        print(f"Using existing {target}: {target.stat().st_size} bytes, SHA256={file_hash(target)}", flush=True)
        return target
    source_url = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
    raw = root / "creditcard.arff"
    if not raw.exists():
        partial = raw.with_suffix(".arff.part")
        print(f"Downloading {source_url}", flush=True)
        request = urllib.request.Request(source_url, headers={"User-Agent": "HMNC-course-project/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as out:
            total = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                out.write(chunk)
                total += len(chunk)
                if total % (20 * 1024 * 1024) == 0:
                    print(f"  downloaded {total // (1024 * 1024)} MiB", flush=True)
        partial.replace(raw)
    print("Parsing original ARFF (may take a minute)...", flush=True)
    records, _ = arff.loadarff(raw)
    df = pd.DataFrame(records)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda value: value.decode() if isinstance(value, bytes) else value)
    df = df.apply(pd.to_numeric)
    df["Class"] = df["Class"].astype(int)
    expected = {"Time", "Amount", "Class", *[f"V{i}" for i in range(1, 29)]}
    if set(df.columns) != expected or len(df) != 284807 or int(df.Class.sum()) != 492:
        raise ValueError("Downloaded data does not match original ULB schema/counts.")
    df.to_csv(target, index=False, float_format="%.17g")
    manifest = {"dataset": "ULB/Worldline Credit Card Fraud Detection", "openml_id": 1597,
                "source_url": source_url, "original_url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
                "downloaded_utc": datetime.now(timezone.utc).isoformat(), "licence_original_as_stated_in_assignment": "DbCL v1.0",
                "raw_bytes": raw.stat().st_size, "raw_sha256": file_hash(raw), "csv_bytes": target.stat().st_size,
                "csv_sha256": file_hash(target), "rows": len(df), "fraud": int(df.Class.sum())}
    (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return target


if __name__ == "__main__":
    download()
