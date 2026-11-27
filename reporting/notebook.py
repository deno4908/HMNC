"""Notebook entry point: generate only the current Matplotlib notebook."""
from __future__ import annotations


def build_notebook(root, result, cfg):
    from reporting.plain_notebook import execute_plain
    return execute_plain(root, cfg.group)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from src.common import Config
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, required=True)
    cfg = Config(parser.parse_args().group)
    root = Path(__file__).resolve().parents[1]
    print(build_notebook(root, root / "results" / f"N{cfg.group:02d}", cfg))
