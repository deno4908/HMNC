"""Execute the current Matplotlib notebook and export its HTML view."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import nbformat
from nbconvert import HTMLExporter

from reporting.plain_notebook import execute_plain
from src.common import Config, save_json, sha256


def execute(group):
    start=time.perf_counter()
    cfg=Config(group)
    path=execute_plain(ROOT,group)
    notebook=nbformat.read(path,as_version=4)
    nbformat.validate(notebook)
    html,_=HTMLExporter().from_notebook_node(notebook)
    destination=ROOT/"deliverables"/f"N{group:02d}"
    destination.mkdir(parents=True,exist_ok=True)
    exported=destination/f"HMNC_N{group:02d}_Matplotlib.html"
    exported.write_text(html,encoding="utf-8")
    cells=[cell for cell in notebook.cells if cell.cell_type=="code"]
    outputs=[output for cell in cells for output in cell.outputs]
    missing=[output.get("data",{}).get("text/markdown","") for output in outputs
             if output.get("data",{}).get("text/markdown","").startswith(("**Chưa có bảng:","**Chưa có hình:","**Chưa có kết quả:"))]
    if missing:
        raise RuntimeError("Notebook contains missing results: "+str(missing))
    save_json(destination/"notebook_build_manifest.json",{
        "group":group,"seed":cfg.seed,"notebook":path.name,"code_cells":len(cells),"executed_cells":sum(c.execution_count is not None for c in cells),
        "embedded_png_images":sum("image/png" in output.get("data",{}) for output in outputs),
        "errors":sum(output.output_type=="error" for output in outputs),"missing_results":len(missing),
        "seconds":time.perf_counter()-start,"notebook_sha256":sha256(path),"html_sha256":sha256(exported)})
    print(f"Executed {len(cells)} cells: {path}\nHTML: {exported}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",type=int,required=True)
    execute(parser.parse_args().group)
