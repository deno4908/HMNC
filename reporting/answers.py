"""Assemble measured evidence for the four assignment questions, without tuning."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.artifacts import Artifacts


def build_answers(result):
    result = Path(result)
    required = ["linear_separability.json", "paired_bootstrap_AP_difference.json", "frozen_choices.json"]
    if not all((result/name).exists() for name in required):
        return None
    read = lambda name: json.loads((result/name).read_text(encoding="utf-8"))
    lp, delta, choices = map(read, required)
    metrics = pd.read_csv(result/"tables"/"Bang_6_5_test_all_models.csv", float_precision="round_trip")
    cost = pd.read_csv(result/"tables"/"Bang_6_7_test_cost_policies.csv", float_precision="round_trip")
    vn = lambda value, digits=4: f"{value:.{digits}f}".replace(".",",")
    if lp["conclusion"] == "not_linearly_separable":
        q1 = "LP bất khả thi (status=2): train không khả tách tuyến tính. PLA không được bảo đảm hội tụ; Pocket giữ nghiệm ít lỗi train nhất nhưng số lỗi vẫn chịu ảnh hưởng lớp đa số."
    elif lp["conclusion"] == "separable":
        q1 = "LP có nghiệm thỏa mọi ràng buộc: train khả tách tuyến tính trong biểu diễn đã kiểm tra. Định lý hội tụ PLA áp dụng với các giả thiết tương ứng; chất lượng test vẫn cần đánh giá riêng."
    else:
        q1 = f"LP status={lp['status']} chưa đủ kết luận khả tách. Số lỗi PLA theo epoch là bằng chứng thực nghiệm, không phải chứng minh không khả tách."
    low, high = delta["CI_low"], delta["CI_high"]
    verdict = ("MLP có AP cao hơn với CI95% nằm trên 0" if low > 0 else
               "Logistic có AP cao hơn với CI95% của ΔAP nằm dưới 0" if high < 0 else
               "Chưa có bằng chứng MLP hơn logistic về AP ở mức 95%; CI chứa 0")
    q2 = f"ΔAP MLP−logistic={vn(delta['delta_AP'])}; CI95%=[{vn(low)}; {vn(high)}], {delta['repetitions']} bootstrap ghép cặp. {verdict}."
    mlp = choices["thresholds"]["MLP"]
    q3 = (f"MLP: τ_F1={vn(mlp['F1'],6)}; τ_cost(c=2,5,10)=({vn(mlp['2'],6)}; {vn(mlp['5'],6)}; {vn(mlp['10'],6)}). "
          "F1 cân bằng số TP/FP/FN; chi phí dùng Amount của FN và phí cho mọi cảnh báo nên hai mục tiêu có thể chọn ngưỡng khác nhau. Các ngưỡng đều chọn ở validation.")
    comparison = metrics[metrics.model.isin([f"{model}_{variant}" for model in ["Logistic", "MLP"] for variant in ["original", "pca", "lda"]])][["model", "AP", "recall_1pct"]]
    ap = comparison.set_index("model").AP
    q4 = (f"AP test logistic (gốc/PCA/LDA)=({vn(ap['Logistic_original'])}/{vn(ap['Logistic_pca'])}/{vn(ap['Logistic_lda'])}); "
          f"MLP=({vn(ap['MLP_original'])}/{vn(ap['MLP_pca'])}/{vn(ap['MLP_lda'])}). "
          "PCA tìm phương sai chung, không dùng nhãn; LDA tìm một hướng phân biệt hai lớp. V1–V28 là PCA của nguồn, còn Time/Amount và các biến mới có thang đo, tương quan khác; PCA bổ sung không được bảo đảm cải thiện AP.")
    scores=metrics.set_index("model")
    validation_sampling=pd.read_csv(result/"tables"/"Bang_6_1_R3_validation.csv").set_index("method")
    calibration=pd.read_csv(result/"tables"/"Bang_6_9_test_calibration.csv").set_index("model")
    label_budget=pd.read_csv(result/"tables"/"Bang_6_8_test_label_budget.csv").groupby("fraction").test_AP.agg(["mean","std"])
    error_groups=pd.read_csv(result/"tables"/"Bang_6_10_error_audit.csv").hypothesis_group.value_counts()
    notes={
        "R1": f"PCA T² có ROC-AUC={vn(scores.loc['PCA_T2','ROC_AUC'])} nhưng AP={vn(scores.loc['PCA_T2','AP'])}. ROC dùng tỷ lệ FP trên rất nhiều giao dịch hợp lệ; AP phản ánh precision khi truy hồi lớp gian lận hiếm nên có thể thấp dù ROC-AUC cao. Ngân sách 0,1%; 0,5%; 1% được báo cáo cho mọi mô hình trong CSV.",
        "R3": f"Lấy mẫu dưới: AP validation trước/sau hiệu chỉnh đều {vn(validation_sampling.loc['Undersampling','val_AP'])}; Brier từ {vn(validation_sampling.loc['Undersampling','Brier'],6)} xuống {vn(validation_sampling.loc['Undersampling_corrected','Brier'],6)}. Trên test, Brier tương ứng từ {vn(calibration.loc['R3_Undersampling','test_Brier'],6)} xuống {vn(calibration.loc['R3_Undersampling_corrected','test_Brier'],6)}. Xếp hạng và độ tin cậy xác suất là hai mục tiêu khác nhau.",
        "R4": f"PCA T²/SPE có AP test {vn(scores.loc['PCA_T2','AP'])}/{vn(scores.loc['PCA_SPE','AP'])}, Recall@1% {vn(scores.loc['PCA_T2','recall_1pct'])}/{vn(scores.loc['PCA_SPE','recall_1pct'])}; MLP có AP {vn(scores.loc['MLP','AP'])}, Recall@1% {vn(scores.loc['MLP','recall_1pct'])}. PCA chỉ fit normal train, k/ngưỡng chọn bằng validation.",
        "labels": "MLP có AP test trung bình ± độ lệch chuẩn theo mức nhãn: "+"; ".join(f"{int(100*fraction)}%: {vn(row['mean'])}±{vn(row['std'])}" for fraction,row in label_budget.iterrows())+". Mỗi mức dùng 5 seed; positive chưa chọn bị loại khỏi train.",
        "errors": "Trong 10 lỗi được chọn theo quy tắc định trước: "+"; ".join(f"{group}: {count}" for group,count in error_groups.items())+". Đây là nhóm giả thuyết dựa trên khoảng cách tới normal train và ngưỡng, không phải kết luận nhân quả."
    }
    answers = {"status": "Measured evidence for student interpretation; no test-based reselection",
               "paragraphs": [q1, q2, q3, q4], "report_notes": notes, "RQ1": {k:v for k,v in lp.items() if k!="constraint_indices"},
               "RQ2": delta, "RQ3": {"thresholds": choices["thresholds"], "test_policies": cost.to_dict("records")},
               "RQ4": comparison.to_dict("records")}
    Artifacts(result).json("research_answers", answers, "B9.2 RQ1-RQ4", "Measured answers to the assignment questions; students must verify and write their interpretation", "reporting.answers.build_answers")
    return answers
