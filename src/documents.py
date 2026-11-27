"""Document building entry point; does not modify frozen trained models."""
from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from reporting.catalog import build_catalog
from reporting.diagnostics import supplemental_evidence
from reporting.documents import (build_review_guide, export_pdfs, progress_pages,
                                 report_pages, write_docx)
from reporting.presentation import build_presentation
from reporting.answers import build_answers
from reporting.notebook import build_notebook
from reporting.hand_worked import build_hand_worked
from src.common import save_json
from src.data_prep import prepare_data


def build_documents(root, result, cfg):
    root,result=Path(root),Path(result)
    destination=root/"deliverables"/f"N{cfg.group:02d}"
    destination.mkdir(parents=True,exist_ok=True)
    # Rebuild report evidence from saved models and train statistics so changes
    # to captions/tables cannot leave stale supplements in an existing run.
    supplemental_evidence(prepare_data(root/"data"/"creditcard.csv"),cfg,result)
    build_answers(result)
    inventory,formulas,lectures=build_catalog(root,result,root/"docs")
    team=json.loads((root/"team.json").read_text(encoding="utf-8"))
    specs,plan=report_pages(result,cfg,team)
    import pandas as pd
    layout=[]
    for i,spec in enumerate(specs,1):
        if spec.get("figure"):
            layout.append({"planned_document_page":i,"report_caption":spec["figure"][1],"source_file":str(spec["figure"][0])})
        if spec.get("table") and spec["table"].get("source"):
            layout.append({"planned_document_page":i,"report_caption":spec["table"]["title"],"source_file":spec["table"]["source"]})
    pd.DataFrame(layout).to_csv(root/"docs"/"doi_chieu_vi_tri_trong_bao_cao.csv",index=False,encoding="utf-8-sig")
    write_docx(specs,destination/f"HMNC_BCCD_N{cfg.group:02d}_De1.docx")
    write_docx(progress_pages(result,cfg),destination/f"HMNC_TienDo_N{cfg.group:02d}_De1.docx")
    build_review_guide(inventory,formulas,lectures,destination/"HuongDan_Bang_Hinh_CongThuc.docx")
    build_hand_worked(root,result,cfg)
    slide_count=build_presentation(result,destination/f"HMNC_Slide_N{cfg.group:02d}_De1.pptx",cfg)
    exported=export_pdfs(root,destination)
    pdf_pages={path.name:len(PdfReader(path).pages) for path in destination.glob("*.pdf")}
    save_json(destination/"document_build_manifest.json",{"planned_report_pages":plan,"actual_pdf_pages":pdf_pages,"slide_count":slide_count,
        "export":exported,"status":"working draft; student analysis, hand calculations, identity and signatures required"})
    if exported.get("returncode",0)!=0:
        raise RuntimeError(f"Office PDF export failed: {exported}")
    notebook=build_notebook(root,result,cfg)
    print(f"Notebook saved: {notebook}",flush=True)
    print(f"Review documents saved: {destination}",flush=True)


if __name__=="__main__":
    import argparse
    from src.common import Config
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",type=int,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        build_documents(root,root/"results"/f"N{args.group:02d}",Config(args.group))
