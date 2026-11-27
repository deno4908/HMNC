"""Compatibility command for the readable Python/Matplotlib notebook builder."""
from __future__ import annotations

import argparse
from pathlib import Path

from reporting.plain_notebook import build_plain, execute_plain

build_combined = build_plain
execute_combined = execute_plain

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(build_plain(root, args.group) if args.build_only else execute_plain(root, args.group))
