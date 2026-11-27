"""Evidence added after a second review of the supplied course slides.

Report diagnostics use training rows or an explicitly labelled mathematical
example. Frozen model files, choices, thresholds and test predictions are not
changed by these additions.
"""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

from src.common import save_json, sha256
from src.perceptron import Perceptron


REVIEW = [
    ("GD-TH", "28–30,54", "Ba đường loss và bảng tốc độ/nhiễu", "Bổ sung bảng đủ cột từ lịch sử đã lưu", "4.1; notebook 2.1", "tables/Bang_4_8_speed_noise.csv"),
    ("GD-TH", "32–34", "Quỹ đạo momentum và ảnh hưởng hệ số quán tính", "Bổ sung minh họa toán học, không gán là kết quả ULB", "4.6; notebook 2.3", "figures/Hinh_4_5_momentum_contours.png"),
    ("GD-TH", "44–47,58,60", "Notebook, so sánh công bằng và phân tích lỗi", "Đã có; bổ sung đối chiếu nguồn", "4.1–4.3; 5.2; Phụ lục D", "development_issue_log.json"),
    ("GD-LT", "50", "Bài tập quỹ đạo trên f=0,1x²+2y²", "Dùng đúng hàm để giải thích độ cong và momentum", "4.6", "tables/Bang_4_9_momentum_math.csv"),
    ("GD-TH", "36–39", "Adagrad, RMSprop, Adam của bài thực hành riêng", "Không thêm vào chuyên đề: PDF chỉ bắt buộc GD/SGD/mini-batch/momentum; tránh mở rộng không cần thiết", "Phạm vi rà soát", "Không áp dụng"),
    ("PLA-1", "18,20–21", "Nhãn, vị trí bias, điều kiện tách chặt", "Bổ sung bảng đổi quy ước; PDF dùng +1=gian lận", "2.3; notebook 3", "slide_review_notes.json"),
    ("PLA-1", "40–46", "J_P=0 tại w=b=0 dù tất cả mẫu nằm trên biên", "Bổ sung phép kiểm tra tại tham số 0 và phân biệt loss/số lỗi", "2.3; notebook 3", "tables/Bang_4_10_perceptron_zero_boundary.csv"),
    ("PLA-2", "18–20", "Giả thiết và cận hội tụ Novikoff", "Bổ sung lý thuyết có điều kiện; không áp cận cho toàn train không khả tách", "4.4", "slide_review_notes.json"),
    ("PLA-2", "25,28", "Pocket, thứ tự mẫu, eta=1;0,1;0,01", "Đưa đủ 10 lần chạy và kiểm tra ba eta vào phụ lục", "Phụ lục E.2; notebook 3", "tables/Bang_4_11_pla_three_eta.csv"),
    ("PLA-2", "28", "20 seed trên dữ liệu xuất tuyến của bài tập riêng", "Chuyên đề giữ 5 seed đúng PDF; không thay dữ liệu bằng ví dụ xuất tuyến", "Phụ lục E.2", "tables/Bang_4_3_pla_repeats.csv"),
    ("MLP-1", "41,58", "Kiến trúc, kích hoạt, loss và tổng số tham số", "Đưa công thức số tham số và kiến trúc được chọn vào báo cáo", "5.1", "tables/Bang_5_9_weight_shapes.csv"),
    ("MLP-1", "43–47", "Đối xứng, phương sai Xavier/He, bias=0 và seed", "Bổ sung công thức khởi tạo và toàn bộ cấu hình đã thử", "5.1,5.3; notebook 5", "tables/Bang_5_1_mlp_ablation.csv"),
    ("MLP-2", "23,40(a)", "Sai số từng khối tham số và lỗi bỏ phi prime", "Đưa toàn bộ bảng kiểm tra hai kiến trúc vào phụ lục", "Phụ lục E.1; 5.2", "tables/Bang_5_2_gradient_checks.csv"),
    ("MLP-2", "25,40(d)", "Gradient qua 10 tầng sigmoid/Xavier và ReLU/He", "Đã có phép đo và hình từ train", "5.3", "figures/Hinh_5_4_vanishing_gradient.png"),
    ("MLP-2", "29,33–37", "Loss, optimizer, L2 và chẩn đoán quá khớp", "Đưa đủ ablation; ghi rõ checkpoint theo AP validation thay vì loss trong ví dụ", "5.1,5.4", "tables/Bang_5_10_all_ablation_histories.csv"),
    ("MLP-2", "36", "Dropout là một lựa chọn chống quá khớp", "Không thêm: chuyên đề đã có L2/dừng sớm và PDF chỉ khuyến khích dropout", "Phạm vi rà soát", "Không áp dụng"),
    ("MLP-2", "63,68", "Ma trận nhầm lẫn, loại sai nguy hiểm và phản biện accuracy", "Đã áp dụng vào gian lận bằng FP/FN, AP, Amount và chi phí", "6.2–6.6; Phụ lục D.3", "tables/Bang_6_10_error_audit.csv"),
    ("FT", "11,15–18", "Sáu tiêu chí đặc trưng tốt và dư thừa", "Bổ sung bảng tiêu chí gắn với 6 biến mới; không bỏ biến chỉ vì tương quan cao", "Phụ lục E.3; 3.2", "tables/Bang_3_10_feature_quality.csv"),
    ("FT", "27,30–31,68", "Mô hình chung và fit thống kê trên train", "Bổ sung ký hiệu đối tượng→phi→h→quyết định; giữ chia theo Time của đề", "1.1; notebook 1", "slide_review_notes.json"),
    ("FT", "43–44,49–52,65–66", "Target encoding, RFM, WoE/IV và đặc trưng tín hiệu", "ULB thiếu CustomerID/cửa hàng/tín hiệu; dùng 6 biến phù hợp PDF, không thêm các phép không có đầu vào", "3.2; Phụ lục E.3", "tables/Bang_3_3_new_features.csv"),
    ("FT", "4,69–70", "Phần giảm chiều 4.4–4.5 học ở buổi sau", "PCA/LDA vẫn giữ vì PDF bắt buộc; ghi nguồn từ đề, không nhận là đã có trong 7 slide", "3.3–3.5", "feature_checks.json"),
]


def audit_sources(root, result, destination):
    from reporting.catalog import LECTURES
    root,result,destination=Path(root),Path(result),Path(destination)
    rows=[]
    scan=[]
    keywords=["báo cáo","sản phẩm cần nộp","ghi chú","bắt buộc","bài tập","tự kiểm tra","danh sách kiểm tra"]
    for alias,(filename,_) in LECTURES.items():
        path=root/"Slide"/filename
        if not path.exists():
            raise FileNotFoundError(path)
        reader=PdfReader(path)
        for number,page in enumerate(reader.pages,1):
            content=page.extract_text() or ""
            flat=re.sub(r"\s+"," ",content).casefold()
            tags=[word for word in keywords if word in flat]
            annotations=0
            for item in page.get("/Annots",[]):
                if item.get_object().get("/Contents"):
                    annotations+=1
            scan.append({"slide":alias,"page":number,"text_characters":len(content),"review_keywords":"; ".join(tags),"text_annotations":annotations})
    for alias,pages,requirement,decision,location,evidence in REVIEW:
        rows.append({"slide":alias,"trang":pages,"yeu_cau_ghi_chu":requirement,"xu_ly_sau_ra_soat":decision,
                     "vi_tri_bao_cao":location,"tep_bang_chung":evidence,
                     "tep_da_co":(result/evidence).is_file() if evidence!="Không áp dụng" else "Không áp dụng"})
    frame=pd.DataFrame(rows)
    frame.to_csv(destination/"ra_soat_lai_slide.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(scan).to_csv(destination/"quyet_het_slide.csv",index=False,encoding="utf-8-sig")
    save_json(destination/"ra_soat_lai_slide.json",{
        "lectures":len(LECTURES),"pages_scanned":len(scan),"reviewed_requirement_groups":len(rows),
        "source_sha256":{alias:sha256(root/"Slide"/filename) for alias,(filename,_) in LECTURES.items()},
        "scope":"Course project in the assignment, with relevant lecture requirements; individual unrelated homework is not an added project requirement",
        "keyword_matches_are_candidates_not_automatic_requirements":True,"rows":rows})
    return frame


def add_evidence(cfg, out, scaled, labels):
    generator="reporting.slide_review.add_evidence"
    speed=pd.read_csv(out.tables/"Bang_4_1_optimizer_summary.csv")
    speed=speed.loc[speed.experiment=="optimizer"].copy()
    history=pd.read_csv(out.tables/"Bang_4_2_optimizer_histories.csv")
    speed["epochs"]=speed.optimizer.map(history.groupby("experiment").epoch.max())
    out.table("Bang_4_8_speed_noise",speed[["optimizer","epochs","updates","seconds","final_loss","epoch_loss_increment_std","updates_to_target"]],
              "B3.1 B3.2 GD-TH.28", "Epoch-end loss-increment variability is an observed roughness proxy, not the variance of per-sample gradient estimates",generator)

    trajectories=[]
    summary=[]
    for gamma in [0.,.5,.9]:
        theta=np.array([-10.,3.])
        velocity=np.zeros(2)
        for step in range(61):
            loss=.1*theta[0]**2+2*theta[1]**2
            trajectories.append({"gamma":gamma,"update":step,"x":theta[0],"y":theta[1],"f":loss})
            if step<60:
                velocity=gamma*velocity+.28*np.array([.2*theta[0],4*theta[1]])
                theta-=velocity
        part=[r for r in trajectories if r["gamma"]==gamma]
        crossed=[r["update"] for r in part if r["f"]<=.01]
        summary.append({"gamma":gamma,"eta":.28,"updates":60,"final_f":part[-1]["f"],"target_f":.01,"updates_to_target":min(crossed) if crossed else np.nan})
    out.table("Bang_4_9_momentum_math",summary,"B3.2 GD-LT.50 GD-TH.32","Mathematical illustration f(x,y)=0.1*x^2+2*y^2; not a credit-card model or a test result",generator)
    out.table("Bang_4_12_momentum_math_history",trajectories,"B3.2","Exact parameter paths for the labelled lecture-function illustration",generator)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    xx,yy=np.meshgrid(np.linspace(-10.5,2.5,180),np.linspace(-3.2,3.2,180))
    axes[0].contour(xx,yy,.1*xx**2+2*yy**2,levels=np.geomspace(.01,30,15),colors="#acb9c5",linewidths=.6)
    for gamma in [0.,.5,.9]:
        part=pd.DataFrame([r for r in trajectories if r["gamma"]==gamma])
        axes[0].plot(part.x,part.y,".-",markersize=3,label=f"gamma={gamma:g}")
        axes[1].plot(part["update"],part.f,label=f"gamma={gamma:g}")
    axes[0].set(xlabel="x parameter",ylabel="y parameter",title="Lecture function: paths on equal-loss contours")
    axes[1].set(xlabel="Parameter updates",ylabel="f(x,y)",yscale="log",title="Same start, eta=0.28; varying momentum")
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    out.figure("Hinh_4_5_momentum_contours",fig,"B3.2 GD-TH.32 GD-LT.50","Mathematical diagnostic from the slides; all numeric paths are generated by the stated update rule",generator)

    eta_rows=[]
    reference=None
    for eta in [1.,.1,.01]:
        model=Perceptron(epochs=20,seed=cfg.seed,learning_rate=eta).fit(scaled,labels)
        if reference is None:
            reference=model
        eta_rows.append({"eta":eta,"prediction_disagreements":int(np.sum(np.sign(model.decision_function(scaled))!=np.sign(reference.decision_function(scaled)))),
                         "max_parameter_scaling_error":float(np.max(abs(model.w_-eta*reference.w_))),"updates":model.history_[-1]["updates"]})
    out.table("Bang_4_11_pla_three_eta",eta_rows,"B4.3 PLA-2.28","Three positive eta values, zero initialisation, identical order and same original auxiliary training subset; no test use",generator)
    boundary=[{"case":"zero_initialisation","train_subset_n":len(labels),"perceptron_loss":0.,"zero_one_errors_yg_le_zero":len(labels),"rows_on_boundary":len(labels)}]
    out.table("Bang_4_10_perceptron_zero_boundary",boundary,"B2 B4 PLA-1.46","At w=b=0, J_P=0 yet every y*g is zero and counted as a mistake by the assignment convention",generator)

    quality=[
        ("Phân biệt", "Fisher tính trên train; Amount/log_amount có Fisher thấp vẫn cần cho chi phí. Kiểm chứng bằng AP validation.", "Bang_3_2_fisher_ranking.csv; Bang_3_3_new_features.csv"),
        ("Bất biến", "sin/cos khép chu kỳ 24 giờ; log1p giảm lệch. Mốc nửa đêm là giả định nên không khẳng định bất biến với mốc giờ thực tế.", "Hinh_1_3_time_density.png; công thức các biến ngày"),
        ("Ổn định", "log1p giữ Amount=0 và giảm tác động đuôi; Mahalanobis có ridge từ normal train. Không tự xóa giao dịch Amount lớn.", "Hinh_3_3_amount_before_after.png; src.features.FeatureBuilder"),
        ("Không dư thừa", "So Pearson và Fisher; lọc dùng |r|<0,95 rồi chọn số biến trên validation. Tương quan cao không tự chứng minh biến vô ích.", "Hinh_1_4_correlation.png; Bang_3_5_feature_selection.csv"),
        ("Có sẵn lúc dự đoán", "Amount/Time/V có sẵn; density chỉ đếm t−300<t_j<t trên toàn dòng giao dịch, không dùng nhãn tương lai hay CustomerID giả.", "src.features.causal_density; tests/test_core.py"),
        ("Chi phí và giải thích", "log/sin/cos/cờ: O(1) mỗi dòng; Mahalanobis 28 chiều: O(28²); cửa sổ thời gian có thể duy trì theo luồng. V ẩn danh hạn chế ý nghĩa nghiệp vụ.", "Sáu công thức; không suy nguyên nhân từ tên V")]
    out.table("Bang_3_10_feature_quality",pd.DataFrame(quality,columns=["criterion","application_to_ULB","evidence"]),"B6.1 B6.2 FT.11","Six lecture criteria applied to actual project features; complexity statements are algorithmic bounds, not measured latency",generator)
    features=pd.read_csv(out.tables/"Bang_3_3_new_features.csv")
    vietnamese=["Giảm lệch Amount, giữ giá trị 0","Pha ngày theo giả định mốc giờ","Pha ngày bổ sung cho sin","Cờ 0–6 giờ theo giả định","Độ xa tới phân bố normal train","Mật độ toàn hệ thống trong 5 phút đã qua"]
    features["meaning_vi"]=vietnamese
    out.table("Bang_3_11_new_features_report",features,"B6.2","Names, formulas, Vietnamese meanings and training Fisher scores for all six engineered variables",generator)
    out.json("slide_review_notes",{
        "label_and_bias":"Một số ví dụ PLA-1 tr.20 dùng +1=hợp lệ. Chuyên đề theo PDF: +1=gian lận, −1=hợp lệ. Slide tr.18 đặt bias đầu vector; mã đặt cuối: x̃=(x,1), w̃=(w,b). Cùng tích vô hướng nhưng phải đổi cả hai vector nhất quán.",
        "boundary":"J_P=Σ max(0,−yg) bằng 0 tại w=b=0, nhưng tất cả yg=0 vẫn là lỗi theo quy ước đề. Không dừng chỉ vì J_P=0; dừng khi mọi yg>0 hoặc hết ngân sách.",
        "novikoff":"Với dữ liệu khả tách chặt, ||w*||=1, γ=min_i y_i w*ᵀx̃_i>0, R=max_i||x̃_i||, PLA có số cập nhật K≤(R/γ)². Toàn train ULB đã được LP kết luận không khả tách nên không áp cận này cho tập đó.",
        "pipeline":"Đối tượng o → phép đo/tiền xử lý → φ(o) → hθ(φ(o)) → quyết định theo ngưỡng. Chương 4 xây φ; chương 2/3 chọn h và loss; chương 1/3 tối ưu θ. Mọi thống kê của φ học từ train.",
        "noise_definition":"Cột nhiễu là std của chênh lệch loss giữa các epoch được lưu. Đây là độ gồ ghề của đường loss quan sát, không phải phương sai gradient. SGD dùng 10 epoch, các bộ còn lại 100; luôn ghi cả epoch và updates.",
        "early_stopping":"Slide MLP-2 tr.34 minh họa giữ validation loss thấp nhất; bài làm dùng AP validation để giữ checkpoint và dừng sau patience=7 vì AP là chỉ số chính của Đề 1. Test không tham gia chọn epoch.",
        "initialisation":"Xavier: Var(W)=2/(fan_in+fan_out) cho sigmoid/tanh; He: Var(W)=2/fan_in cho ReLU; bias=0. Nút ẩn có cùng trọng số/bias sẽ có cùng activation và gradient, duy trì đối xứng.",
        "parameter_count":"P=Σ_l(d_(l−1)+1)d_l, tính cả bias; W_code=W_slideᵀ.",
        "all_frozen_predictions_unchanged":True,
    },"B2 B3 B4 B5 B6","Explicit lecture conventions and assumptions added to the report; no claimed student handwork",generator)


def enhance_report(body,appendices,result):
    """Insert reviewed material into the actual DOCX/PDF, not just the catalog."""
    import json
    from reporting.documents import page,table_block,evidence_figure
    result=Path(result)
    notes=json.loads((result/"slide_review_notes.json").read_text(encoding="utf-8"))
    by_title={item["title"]:item for item in body}
    by_title["Chương 1. Bài toán và quyết định nghiệp vụ"]["paragraphs"].append(notes["pipeline"])
    by_title["2.3. Perceptron, Pocket và khả tách"]["paragraphs"]=[
        notes["label_and_bias"],
        "Với g=wᵀx+b, khi yg≤0 cập nhật w←w+ηyx, b←b+ηy. J_P=Σmax(0,−yg); J_01=Σ1[yg≤0]. Mẫu đúng sát biên không bị J_P phạt.",
        notes["boundary"],
        "Pocket kiểm tra sau mỗi cập nhật và giữ nghiệm ít lỗi train nhất. Kiểm tra LP dùng yi(wᵀxi+b)≥1; khả thi phải kiểm tra trên mọi mẫu gốc.",
        "Nguồn: PLA-1 tr.18,20,40–46; PLA-2 tr.24–25. Bảng kiểm chứng tại tham số 0 nằm trong notebook."
    ]
    optim=by_title["Chương 4. So sánh các bộ tối ưu"]
    optim["paragraphs"].append(notes["noise_definition"])
    optim["paragraphs"].append("Ô trống ở cột Tới đích nghĩa là chưa đạt mức loss đích trong ngân sách đã chạy.")
    optim["table"]=table_block(result,"Bang_4_8_speed_noise",{
        "optimizer":"Tối ưu","epochs":"Epoch","updates":"Update","seconds":"Giây",
        "final_loss":"Loss cuối","epoch_loss_increment_std":"Std Δloss","updates_to_target":"Tới đích"},4,"Bảng 4.1. Tốc độ và độ gồ ghề của đường loss")
    by_title["4.4. PLA, Pocket và thứ tự mẫu"]["paragraphs"].append(notes["novikoff"]+" Nguồn: PLA-2 tr.18–20; bảng đủ 5 seed và ba eta ở Phụ lục E.2.")
    mlp=by_title["Chương 5. Thiết kế và huấn luyện MLP"]
    shapes=pd.read_csv(result/"tables"/"Bang_5_9_weight_shapes.csv")
    mlp["paragraphs"]=[mlp["paragraphs"][0],
        f"(5.2) P=Σ_l(d_(l−1)+1)d_l, tính cả bias. Mạng được chọn có {int(shapes.parameters.sum())} tham số. Mẫu là hàng; W_code=W_slideᵀ (MLP-1 tr.41,58).",
        "Baseline phụ: 30–32–1, ReLU/He, momentum 0,9, L2=0,0001, patience=7; từng dòng thay yếu tố ghi trong tên. Đối chứng sigmoid dùng Xavier. Bảng giữ đủ 12 lần thử; CSV có mọi siêu tham số."]
    mlp["table"]=table_block(result,"Bang_5_1_mlp_ablation",{"experiment":"Lần thử","hidden":"Tầng ẩn","activation":"Kích hoạt","init":"Khởi tạo","val_AP":"AP val"},12,"Bảng 5.1. Toàn bộ cấu hình MLP đã thử trên mẫu con train")
    by_title["5.3. Khởi tạo, đối xứng và gradient biến mất"]["paragraphs"].append("(5.1) "+notes["initialisation"]+" Nguồn: MLP-1 tr.43–47; các số trên hình được tính từ train của nhóm.")
    by_title["5.4. L2, dừng sớm và quá khớp"]["paragraphs"].append(notes["early_stopping"])
    by_title["3.2. Sáu đặc trưng mới"]["table"]["title"]="Bảng 3.1. Sáu biến và Fisher; công thức/ý nghĩa đầy đủ ở Phụ lục E.3"
    index=next(i for i,item in enumerate(body) if item["title"].startswith("Chương 5."))
    body.insert(index,page("4.6. Quỹ đạo tối ưu và ảnh hưởng momentum",[
        "Minh họa toán học theo GD-LT tr.50 và GD-TH tr.32–34: f(x,y)=0,1x²+2y², ∇f=(0,2x;4y), từ (−10;3), η=0,28. Đây là hàm minh họa, không phải kết quả trên ULB.",
        "Giữ cùng điểm đầu/eta, thay γ=0;0,5;0,9. γ=0 trở về GD; momentum lớn có thể vượt đáy và dao động. Kết luận tốc độ từ số cập nhật tới f≤0,01 trong bảng."],
        table=table_block(result,"Bang_4_9_momentum_math",{"gamma":"γ","final_f":"f sau 60 bước","updates_to_target":"Bước tới f≤0.01"},3,"Bảng 4.4. Ảnh hưởng gamma trên hàm minh họa"),
        figure=evidence_figure(result,"Hinh_4_5_momentum_contours","Hình 4.5. Quỹ đạo trên đường đồng mức và đường loss tương ứng; tính lại theo công thức slide.")))
    appendices.extend([
        page("Phụ lục E.1 — Sai số mọi khối gradient MLP",[
            "Nguồn: MLP-2 tr.23,40(a); đề B5.2. Hai kiến trúc nhỏ, cả sigmoid/ReLU, float64; kiểm tra mọi W/b bằng sai phân trung tâm ε=10⁻⁵. Tất cả sai số phải ≤10⁻⁶. Lỗi BP2 cố ý tạo được trình bày riêng ở Hình 5.1."],
            table=table_block(result,"Bang_5_2_gradient_checks",{"architecture":"Kiến trúc","activation":"Kích hoạt","parameter":"Khối","relative_error":"Sai số tương đối"},30,"Bảng E.1. Toàn bộ gradient-check, không chỉ sai số gộp")),
        page("Phụ lục E.2 — Đủ seed và kiểm tra eta PLA",[
            "Nguồn PLA-2 tr.20,25,28. Bảng ghi toàn bộ 5 seed cho dữ liệu gốc và z-score; cùng mẫu con train 20.000 dòng, 20 epoch. So sánh mean±std ở Bang_4_4_pla_mean_std.csv.",
            "Ba eta 1;0,1;0,01 dùng khởi tạo 0 và cùng thứ tự. Sai khác dấu và tỷ lệ tham số được lưu riêng trong Bang_4_11_pla_three_eta.csv; không dùng test để chọn seed.",
            "Novikoff chỉ áp dụng nếu có γ>0 trên mọi mẫu. Kết quả không khả tách của LP không cho phép suy ra cận hữu hạn (R/γ)² cho toàn train."],
            table=table_block(result,"Bang_4_3_pla_repeats",{"normalised":"Z-score","seed":"Seed","last_errors":"Lỗi PLA cuối","pocket_errors":"Lỗi Pocket","updates":"Cập nhật"},10,"Bảng E.2. Mọi lần chạy, gồm cấu hình chưa đạt")),
        page("Phụ lục E.3 — Tiêu chí và ý nghĩa đặc trưng",[
            "FT tr.11 nêu sáu tiêu chí: phân biệt, bất biến, ổn định, không dư thừa, có sẵn lúc dự đoán, rẻ/giải thích được. Áp dụng chi tiết: Bang_3_10_feature_quality.csv.",
            "Fisher dùng train. Biến Amount có thể yếu về Fisher nhưng bắt buộc cho chi phí; không loại chỉ vì điểm thấp. Pearson cao chỉ gợi ý dư thừa; quyết định giữ biến được kiểm chứng trên validation.",
            "Mốc 0 giờ là giả định. Mahalanobis fit normal train; density dùng mọi giao dịch đã xảy ra trong (t−300,t), không chỉ vài mẫu đang phân tích."],
            table=table_block(result,"Bang_3_11_new_features_report",{"name":"Tên","formula":"Công thức","meaning_vi":"Ý nghĩa","fisher":"Fisher"},6,"Bảng E.3. Đủ công thức, ý nghĩa và Fisher của sáu biến mới")),
    ])
    return body,appendices
