"""Create a reviewable local ZIP; never upload or fabricate student history."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


def package(root,group):
    root=Path(root).resolve()
    prefix=f"HMNC_BCCD_N{group:02d}_De1"
    destination=root/"deliverables"/f"N{group:02d}"/f"{prefix}_MaNguon.zip"
    destination.parent.mkdir(parents=True,exist_ok=True)
    folders=["src","reporting","scripts","tests","docs"]
    files=[root/name for name in ["README.md","requirements.txt","requirements-notebook.txt","run_all.py","team.json",".gitignore",f"HMNC_N{group:02d}_Matplotlib.ipynb"]]
    for folder in folders:
        files.extend(path for path in (root/folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    files.extend([root/"data"/"download_data.py",root/"data"/".gitkeep",root/"data"/"download_manifest.json"])
    results=root/"results"/f"N{group:02d}"
    if results.exists():
        files.extend(path for path in results.rglob("*") if path.is_file())
    documents=destination.parent
    files.extend(path for path in documents.iterdir() if path.is_file() and path.suffix.lower() in [".docx",".pdf",".pptx",".json",".html"])
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(set(files)):
            if path.exists():
                archive.write(path,Path(prefix)/path.relative_to(root))
    with zipfile.ZipFile(destination) as archive:
        corrupt=archive.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt ZIP entry: {corrupt}")
        if any(name.endswith(("creditcard.csv","creditcard.arff")) for name in archive.namelist()):
            raise AssertionError("Raw data accidentally packaged")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes)")
    return destination


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",type=int,required=True)
    args=parser.parse_args()
    package(Path(__file__).resolve().parents[1],args.group)
