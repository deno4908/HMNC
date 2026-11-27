"""Read-only verification of the saved experiment and document evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader
from pptx import Presentation
from sklearn.metrics import average_precision_score

from run_all import source_fingerprint
from src.common import Config, save_json, sha256
from src.data_prep import FEATURES, prepare_data
from src.evaluate import threshold_metrics
from src.features import fisher_scores


def audit(group, notebook=True):
    result=ROOT/"results"/f"N{group:02d}"
    documents=ROOT/"deliverables"/f"N{group:02d}"
    records=[]
    def check(name,condition,evidence):
        records.append({"check":name,"passed":bool(condition),"evidence":evidence})
    def read(name):
        return json.loads((result/f"{name}.json").read_text(encoding="utf-8"))
    def table(name):
        return pd.read_csv(result/"tables"/f"{name}.csv",float_precision="round_trip")
    cfg=Config(group)
    data=prepare_data(ROOT/"data"/"creditcard.csv")
    check("B1 original data and duplicate counts",data.audit["raw_rows"]==284807 and data.audit["raw_fraud"]==492 and data.audit["duplicates_removed"]==1081 and data.audit["clean_fraud"]==473,"data_audit.json; independently prepared source CSV")
    check("B1 chronological split and no duplicate overlap",[len(data.train),len(data.validation),len(data.test)]==[170235,56745,56746],"prepare_data checks full-record hash overlap and time order")
    frozen=read("freeze_manifest")
    state=joblib.load(result/"trained_state.joblib")
    check("B10 frozen source/data/model integrity",frozen["fingerprint"]["source_sha256"]==source_fingerprint(ROOT) and frozen["fingerprint"]["data_sha256"]==data.audit["source_sha256"] and frozen["state_sha256"]==sha256(result/"trained_state.joblib"),"freeze_manifest.json; recomputed hashes")
    check("B1 group and seed",frozen["fingerprint"]["config"]["group"]==group and frozen["fingerprint"]["config"]["seed"]==2026+group,"freeze_manifest.json")
    scaler=state["transforms"]["original_scaler"]
    check("B1 scaler fit only on train",np.allclose(scaler.mean_,data.train[FEATURES].to_numpy().mean(axis=0),atol=1e-12),"recomputed train means against frozen scaler")
    normal=data.train.loc[data.train.Class==0,FEATURES].to_numpy()
    check("R4 normal-only PCA scaler",np.allclose(state["anomaly"]["scaler"].mean_,normal.mean(axis=0),atol=1e-12),"normal train means against frozen anomaly scaler")
    check("B3 logistic finite differences",read("logistic_gradient_check")["relative_error"]<=1e-6,"logistic_gradient_check.json")
    gradients=table("Bang_5_2_gradient_checks")
    check("B5 all MLP parameter checks on two architectures",gradients.architecture.nunique()>=2 and gradients.relative_error.max()<=1e-6 and gradients.activation.nunique()>=2,"Bang_5_2_gradient_checks.csv")
    check("B6 PCA eigenvalue agreement",read("feature_checks")["pca_eigen_max_abs_error"]<=1e-6,"feature_checks.json")
    check("B4 LP certificate",read("linear_separability")["conclusion"] in ["separable","not_linearly_separable"],"linear_separability.json, solver status and original constraint indices")
    eta=read("pla_eta_invariance")
    check("B4 eta invariance",eta["prediction_disagreements"]==0 and eta["max_parameter_scaling_error"]<1e-10,"pla_eta_invariance.json")
    repeats=table("Bang_4_3_pla_repeats")
    check("B4 at least five seeds",repeats.seed.nunique()>=5,"Bang_4_3_pla_repeats.csv")
    ablations=table("Bang_5_1_mlp_ablation")
    check("B5 controlled architecture/initialisation/optimisation comparisons",len(ablations)>=12 and {"baseline","width_64","depth_64_32","sigmoid_xavier","zero_init","constant_init","sgd","no_l2","no_early_stop"}.issubset(set(ablations.experiment)),"Bang_5_1_mlp_ablation.csv")
    hand=read("Phu_luc_A_computed_reference")
    rng=np.random.default_rng(cfg.seed)
    ytrain=data.train.Class.to_numpy()
    pos=rng.choice(np.flatnonzero(ytrain==1),3,replace=False)
    neg=rng.choice(np.flatnonzero(ytrain!=1),3,replace=False)
    expected=np.array([pos[0],neg[0],pos[1],neg[1],pos[2],neg[2]])
    strong=np.argsort(-fisher_scores(data.train[FEATURES].to_numpy(),ytrain),kind="stable")[:2]
    check("B7 exact assigned six samples and top original Fisher features",np.array_equal(expected,hand["train_indices"]) and hand["feature_names"]==[FEATURES[i] for i in strong],"independent default_rng draw and Fisher calculation")
    check("B7 independent reference formulas",hand["logistic"]["independent_core_max_abs_error"]<=1e-4 and hand["mlp"]["independent_core_max_abs_error"]<=1e-4,"computed reference; does not certify student handwork")
    budget=table("Bang_6_3_R4_labels_validation")
    check("R4 all four label levels with five repeats",set(budget.fraction)=={.1,.25,.5,1.} and budget.groupby("fraction").seed.nunique().min()>=5 and budget.negative_used.nunique()==1,"Bang_6_3_R4_labels_validation.csv; exclusions in src.experiments.label_budget_experiment")
    samples=read("resampling_manifest")
    check("R3 train-only undersampling ratio",abs(samples["beta_actual"]-.1)<1/len(normal) and samples["train_original"]==len(data.train),"resampling_manifest.json")
    predictions=np.load(result/"test_predictions_full_precision.npz")
    csv=table("test_predictions")
    metrics=table("Bang_6_5_test_all_models")
    correct=True
    for row in metrics.itertuples():
        values=predictions[row.model]
        correct &= np.array_equal(values,csv[row.model].to_numpy())
        correct &= abs(average_precision_score(predictions["Class"],values)-row.AP)<1e-12
        for budget_rate in [.001,.005,.01]:
            tag=f"{100*budget_rate:g}pct"
            correct &= int(metrics.loc[metrics.model==row.model,f"alerts_{tag}"].iloc[0])==int(np.ceil(budget_rate*len(data.test)))
    check("R1 every test AP, alert budget and CSV round trip",correct and {"Majority","Logistic_original","PLA","Pocket","MLP","PCA_T2","PCA_SPE"}.issubset(set(metrics.model)),"independently recomputed AP from binary float64 predictions; all declared models")
    policies=table("Bang_6_7_test_cost_policies")
    correct=True
    for row in policies.itertuples():
        values=threshold_metrics(predictions["Class"],predictions[row.model],predictions["Amount"],row.threshold,row.c)
        correct &= all(np.isclose(values[key],getattr(row,key),atol=1e-9) for key in ["TP","FP","FN","TN","cost","alerts"])
    check("R2 all 18 policies count TP+FP alert fees",correct and len(policies)==18,"independently recomputed costs at saved thresholds")
    confidence=table("Bang_6_6_test_AP_confidence")
    check("B9 all confidence intervals and paired comparison",confidence.bootstrap_n.min()>=1000 and len(confidence)==len(metrics) and read("paired_bootstrap_AP_difference")["repetitions"]>=1000,"all model CIs plus paired ΔAP")
    errors=table("Bang_6_10_error_audit")
    check("B9 ten real errors with evidence",len(errors)>=10 and all((row.score>=row.threshold)!=bool(row.actual) for row in errors.itertuples()) and "hypothesis_group" in errors,"ten saved FP/FN; train-only Mahalanobis evidence")
    index=read("artifact_index")
    check("B10 complete artifact hashes",all((result/item["file"]).exists() and sha256(result/item["file"])==item["sha256"] for item in index),f"{len(index)} registered artifacts, recomputed SHA-256")
    inventory=pd.read_csv(ROOT/"docs"/"danh_muc_bao_cao.csv")
    check("B1-B10 R1-R4 evidence inventory",len(inventory)>=42 and not inventory.trang_thai.str.contains("Chờ").any(),"docs/DANH_MUC_BAO_CAO_N06.xlsx; requirement-to-file inventory")
    pdf=PdfReader(documents/f"HMNC_BCCD_N{group:02d}_De1.pdf")
    compact=lambda value:re.sub(r"\s+","",value)
    texts=[compact(page.extract_text() or "") for page in pdf.pages]
    find=lambda title:next(i for i,text in enumerate(texts) if compact(title) in text)
    body_start=find("Chương 1. Bài toán và quyết định nghiệp vụ")
    references=find("Tài liệu tham khảo và việc nhóm cần xác nhận")
    appendix=find("Phụ lục A.1 — Mẫu và logistic")
    check("B10 report body and appendix page limits",25<=references-body_start<=35 and len(pdf.pages)-appendix<=15,f"actual PDF: body={references-body_start}, appendix={len(pdf.pages)-appendix}, total={len(pdf.pages)}")
    progress=PdfReader(documents/f"HMNC_TienDo_N{group:02d}_De1.pdf")
    slides=Presentation(documents/f"HMNC_Slide_N{group:02d}_De1.pptx")
    check("Progress report and slide count",2<=len(progress.pages)<=3 and len(slides.slides)<=15,f"progress={len(progress.pages)} pages; slides={len(slides.slides)}")
    doc=Document(documents/f"HMNC_BCCD_N{group:02d}_De1.docx")
    scan=pd.read_csv(ROOT/"docs"/"quyet_het_slide.csv")
    review=json.loads((ROOT/"docs"/"ra_soat_lai_slide.json").read_text(encoding="utf-8"))
    from reporting.catalog import LECTURES
    check("Slide review covers provided sources",len(scan)==430 and scan.slide.nunique()==7 and all(sha256(ROOT/"Slide"/LECTURES[alias][0])==digest for alias,digest in review["source_sha256"].items()),"430 page records, 7 independently hashed lecture PDFs")
    report_text="\n".join(p.text for p in doc.paragraphs)+"\n"+"\n".join(cell.text for table_item in doc.tables for row in table_item.rows for cell in row.cells)
    expected=["Quỹ đạo tối ưu và ảnh hưởng momentum","Std Δloss","no_early_stop","Phụ lục E.1","Phụ lục E.2","Phụ lục E.3","J_01", "P=Σ_l"]
    check("Reviewed lecture additions rendered in report",all(word in report_text for word in expected),"DOCX paragraphs and table cells: optimizer variability, full MLP trials, formulas and three added appendices")
    three_eta=table("Bang_4_11_pla_three_eta")
    check("PLA three-eta lecture check",set(three_eta.eta)=={1.,.1,.01} and (three_eta.prediction_disagreements==0).all() and three_eta.max_parameter_scaling_error.max()<1e-10,"Same auxiliary train subset/order; exact recorded disagreement and floating-point scaling errors")
    section=doc.sections[0]
    check("B10 A4 and body formatting",abs(section.left_margin.cm-3)<.01 and abs(section.right_margin.cm-2)<.01 and abs(section.page_width.cm-21)<.01 and doc.styles["Normal"].font.name=="Times New Roman" and doc.styles["Normal"].font.size.pt==13 and doc.styles["Normal"].paragraph_format.line_spacing==1.3,"DOCX section and Normal style inspected")
    check("Four research questions",len(read("research_answers")["paragraphs"])==4,"research_answers.json, source measurements and rendered conclusion")
    run=read("run_manifest")
    check("B10 one-command full CPU runtime",run["stage"]=="all" and run["official"] and run["seconds_excluding_download"]<=3600,f"measured {run['seconds_excluding_download']:.2f} seconds including document generation")
    if notebook:
        import nbformat
        nb=nbformat.read(ROOT/f"HMNC_N{group:02d}_Matplotlib.ipynb",as_version=4)
        nbformat.validate(nb)
        codes=[c for c in nb.cells if c.cell_type=="code"]
        outputs=[output for cell in codes for output in cell.outputs]
        images=sum("image/png" in output.get("data",{}) for output in outputs)
        check("Notebook actual kernel execution and embedded charts",all(c.execution_count is not None for c in codes) and not any(o.output_type=="error" for o in outputs) and images>=20,f"{len(codes)} code cells; {images} embedded PNG charts")
        combined_path=ROOT/f"HMNC_N{group:02d}_Matplotlib.ipynb"
        combined=nbformat.read(combined_path,as_version=4)
        nbformat.validate(combined)
        code_cells=[c for c in combined.cells if c.cell_type=="code"]
        chart_cells=[c for c in code_cells if c.metadata.get("hmnc_plot_names")]
        chart_names=[name for c in chart_cells for name in c.metadata.hmnc_plot_names]
        rendered=[o for c in code_cells for o in c.outputs]
        manifest=json.loads((documents/"combined_notebook_manifest.json").read_text(encoding="utf-8"))
        readable=(combined.metadata.hmnc.get("format")=="plain-numeric-v1"
                  and len(chart_names)==len(set(chart_names))==27
                  and all("plt.subplots(" in c.source and "plt.show()" in c.source for c in chart_cells)
                  and not any("HMNC_RESULTS_ZIP" in c.source or "b64decode" in c.source
                              or c.source.startswith("%%hmnc_module") or "Image(" in c.source for c in code_cells))
        executed=(all(c.execution_count is not None for c in code_cells)
                  and not any(o.output_type=="error" for o in rendered)
                  and sum("image/png" in o.get("data",{}) for o in rendered)==27
                  and manifest["notebook_sha256"]==sha256(combined_path)
                  and manifest["standalone_run_verified"] and manifest["original_files_preserved"])
        check("Combined notebook uses ordinary Python and live Matplotlib",readable and executed,
              f"{len(code_cells)} executed Python cells; 27 Matplotlib plots; no input image loader/encoded archive; verified with one notebook only")
    outcome={"implementation_checks_passed":all(row["passed"] for row in records),"checks":records,
             "human_review_required":["Names, class, instructor and contribution/signatures must be genuine", "Independent hand calculations and authorship/AI disclosure required by assignment", "Students must read and cite the stated references and write their interpretation"]}
    save_json(ROOT/"docs"/"kiem_tra_ky_thuat.json",outcome)
    for row in records:
        print(("PASS " if row["passed"] else "FAIL ")+row["check"]+" | "+row["evidence"])
    if not outcome["implementation_checks_passed"]:
        raise SystemExit(1)
    return outcome


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",type=int,required=True)
    parser.add_argument("--skip-notebook",action="store_true")
    args=parser.parse_args()
    audit(args.group,notebook=not args.skip_notebook)
