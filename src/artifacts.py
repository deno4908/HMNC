from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import save_json, sha256


class Artifacts:
    def __init__(self, root):
        self.root = Path(root)
        self.tables = self.root / "tables"
        self.figures = self.root / "figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        index = self.root / "artifact_index.json"
        import json
        self.index = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
        plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.grid": True, "grid.alpha": 0.2})

    def _register(self, path, rubric, caption, generator):
        relative = str(path.relative_to(self.root)).replace("\\", "/")
        row = dict(file=relative, rubric=rubric, caption=caption, generator=generator, sha256=sha256(path))
        self.index = [item for item in self.index if item["file"] != relative] + [row]
        save_json(self.root / "artifact_index.json", self.index)
        pd.DataFrame(self.index).to_csv(self.tables / "Phu_luc_D_truy_vet.csv", index=False, encoding="utf-8-sig")

    def table(self, name, data, rubric, caption, generator="src.experiments"):
        path = self.tables / f"{name}.csv"
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        # Preserve score ordering near 0/1 so reloading the CSV reproduces AP,
        # tied-score groups and chosen thresholds, rather than adding rounding ties.
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")
        self._register(path, rubric, caption, generator)
        return frame

    def figure(self, name, fig, rubric, caption, generator="src.experiments"):
        path = self.figures / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        self._register(path, rubric, caption, generator)

    def json(self, name, data, rubric, caption, generator="src.experiments"):
        path = self.root / f"{name}.json"
        save_json(path, data)
        self._register(path, rubric, caption, generator)

    def arrays(self, name, data, rubric, caption, generator="src.experiments"):
        path=self.root/f"{name}.npz"
        np.savez_compressed(path,**data)
        self._register(path,rubric,caption,generator)

