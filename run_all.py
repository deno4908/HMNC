"""One-command reproducible CPU pipeline. Group number is mandatory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import joblib
from threadpoolctl import threadpool_limits

from data.download_data import download
from src.artifacts import Artifacts
from src.common import Config, environment, object_hash, save_json, sha256
from src.data_prep import prepare_data
from src.experiments import final_evaluation, log, train_validation


def source_fingerprint(root):
    paths = sorted((root / "src").glob("*.py")) + [root / "run_all.py"]
    return object_hash({p.name: sha256(p) for p in paths if p.name != "documents.py"})


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, type=int, help="Lecturer-assigned G, e.g. 6 -> SEED 2032")
    parser.add_argument("--stage", choices=["all", "validation", "final"], default="all")
    parser.add_argument("--data", type=Path, help="Original creditcard.csv; otherwise download if missing")
    parser.add_argument("--output", type=Path, help="Result directory; default results/Nxx")
    parser.add_argument("--smoke", action="store_true", help="Validation-only development run; never produces official test results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-documents", action="store_true", help="Skip building review documents")
    args = parser.parse_args()
    if not 1 <= args.group <= 99:
        parser.error("--group must be the assigned integer G from 1 to 99")
    if args.threads < 1:
        parser.error("--threads must be positive")
    root = Path(__file__).resolve().parent
    cfg = Config(group=args.group, threads=args.threads, **(dict(smoke=True, aux_size=2000, epochs=3, repeats=2, bootstrap=25, patience=2) if args.smoke else {}))
    stage = "validation" if args.smoke else args.stage
    result = args.output or root / "results" / (f"N{args.group:02d}" + ("_smoke" if args.smoke else ""))
    result.mkdir(parents=True, exist_ok=True)
    state_path, freeze_path = result / "trained_state.joblib", result / "freeze_manifest.json"
    final_path = result / "final_manifest.json"
    started = time.perf_counter()
    data_path = args.data or root / "data" / "creditcard.csv"
    if not data_path.exists():
        data_path = download(root / "data")
    # Dataset download time deliberately excluded from the <=60 minute runtime.
    started = time.perf_counter()
    split = prepare_data(data_path)
    fingerprint = {"config": cfg.to_dict(), "data_sha256": split.audit["source_sha256"], "source_sha256": source_fingerprint(root)}
    save_json(result / "environment.json", environment())
    out = Artifacts(result)
    with threadpool_limits(limits=cfg.threads):
        if stage in ("all", "validation"):
            if final_path.exists():
                previous = json.loads(freeze_path.read_text(encoding="utf-8"))
                if previous["fingerprint"] != fingerprint:
                    raise RuntimeError("Final test already evaluated with another frozen configuration. Use validation-only in a new output folder; never retune after test.")
                log("Existing final run found; verify/reproduce frozen evaluation without reselecting models")
                state = joblib.load(state_path)
            else:
                state = train_validation(split, cfg, out)
                joblib.dump(state, state_path, compress=3)
                save_json(freeze_path, {"fingerprint": fingerprint, "state_sha256": sha256(state_path), "test_evaluated": False, "validation_seconds": state["validation_seconds"]})
        else:
            if not freeze_path.exists() or not state_path.exists():
                raise RuntimeError("Run --stage validation first to create frozen models")
            frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
            if frozen["fingerprint"] != fingerprint or frozen["state_sha256"] != sha256(state_path):
                raise RuntimeError("Frozen model/config/source/data integrity mismatch; final evaluation refused")
            state = joblib.load(state_path)
        if stage in ("all", "final"):
            final = final_evaluation(split, state, cfg, out)
            final.update(config=cfg.to_dict(), fingerprint=fingerprint, state_sha256=sha256(state_path), total_seconds_excluding_download=time.perf_counter()-started)
            save_json(final_path, final)
            log(f"Final metrics saved; {final['model_count']} models, {final['test_rows']} test rows")
        if not args.no_documents and not cfg.smoke:
            from src.documents import build_documents
            build_documents(root, result, cfg)
    elapsed = time.perf_counter()-started
    save_json(result / "run_manifest.json", {"config": cfg.to_dict(), "stage": stage, "seconds_excluding_download": elapsed,
                                            "under_60_minutes": elapsed <= 3600, "official": not cfg.smoke,
                                            "validation_seconds": state["validation_seconds"], "result_directory": str(result)})
    log(f"Complete: {result} | runtime {elapsed/60:.2f} minutes (download excluded)")


if __name__ == "__main__":
    main()
