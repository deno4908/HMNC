from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from .documents import read_json


def build_presentation(result, destination, cfg):
    result=Path(result)
    ppt=Presentation()
    ppt.slide_width,ppt.slide_height=Inches(13.333),Inches(7.5)
    audit=read_json(result,"data_audit",{})
    choice=read_json(result,"frozen_choices",{})
    delta=read_json(result,"paired_bootstrap_AP_difference",{})
    lp=read_json(result,"linear_separability",{})
    slides=[
        ("PHÁT HIỆN GIAN LẬN THẺ TÍN DỤNG",[f"Nhóm {cfg.group:02d} · SEED {cfg.seed}","Học máy nâng cao · Đề 1 theo PDF","Bản thuyết trình để nhóm kiểm tra và tự diễn giải"],None,"SV1 · 20 giây. Nêu tên nhóm và bài toán, tránh nhầm số Đề 4 ban đầu."),
        ("Bài toán: ít nhãn dương, ít lượt xác minh",[f"Gốc: {audit.get('raw_rows','?')} giao dịch, {audit.get('raw_fraud','?')} gian lận","Chỉ số chính: AP; thêm Recall khi chỉ cảnh báo 1%","Bỏ sót mất Amount; mọi cảnh báo đều chịu phí c"],"Hinh_1_1_labels","SV1 · 40 giây. Giải thích tại sao accuracy cao chưa chứng minh mô hình hữu ích."),
        ("Dữ liệu và chia tập đúng thời gian",[f"Loại {audit.get('duplicates_removed','?')} dòng trùng; giữ {audit.get('clean_rows','?')} dòng","Train 60% → validation 20% → test 20%","Time tương đối; không có CustomerID; Amount không tự gán USD/VND"],"Hinh_1_3_time_density","SV1 · 45 giây. Đọc số gian lận từng tập từ Bang_1_1_split_counts.csv."),
        ("Ngăn rò rỉ trước khi huấn luyện",["Scaler, Fisher, PCA, LDA: chỉ fit train","Resampling: chỉ train, sau khi chia","Validation: chọn cấu hình, dừng sớm, ngưỡng","Test: chỉ đánh giá cấu hình đã khóa"],None,"SV1 · 35 giây. Liên hệ FT trang 30–31. Không dùng cách chia ngẫu nhiên của ví dụ khác."),
        ("Logistic: weighted BCE và gradient",["J = mean(a·BCE) + λ||w||²/2; không phạt bias","∂ell/∂z = a(p−y)","∇wJ = Xᵀ[a⊙(p−y)]/n + λw","Kiểm tra sai phân hữu hạn ≤10⁻⁶"],None,"SV2 · 45 giây. Tự suy dẫn sigmoid+BCE, giải thích hệ số n và trọng số lớp."),
        ("Các lần thử tối ưu chưa đạt",["Cùng khởi tạo; thử bốn eta","Giữ các đường loss dao động/lớn","So sánh trước–sau z-score bằng số liệu thật"],"Hinh_4_2_learning_rates","SV2 · 60 giây. Chọn một cấu hình chưa đạt từ Bang_4_7_failed_trial_log, nêu triệu chứng, sửa và kết quả."),
        ("PLA, Pocket và khả tách",[f"LP: {lp.get('conclusion','chưa có')}","Pocket giữ nghiệm ít lỗi nhất qua mọi cập nhật","Số lỗi đa số không thay AP/Recall theo ngân sách"],"Hinh_4_3_pla_pocket","SV3 · 45 giây. Giải thích yg≤0, eta-invariance khi w0=0, và chứng cứ LP."),
        ("Đặc trưng và giảm chiều",["Sáu đặc trưng mới có căn cứ và tính nhân quả","Fisher, PCA, LDA, lọc và nhúng L1","So sánh cùng mô hình trên năm biểu diễn"],"Hinh_3_2_fisher_ranking","SV4 · 45 giây. Không gán ý nghĩa khách hàng cho V ẩn danh; nêu vì sao không có RFM."),
        ("MLP: kiến trúc và kiểm chứng",[str(choice.get("MLP_settings","Chờ lựa chọn validation")),"Cùng kiến trúc để đối chứng thư viện","Có khởi tạo 0/hằng số và cấu hình kém trong bảng"],"Hinh_5_5_network_architecture","SV4 · 45 giây. Nêu W_code=W_slide chuyển vị, BP1–BP4 và stratified batch không nhân đôi trọng số."),
        ("Tạo lỗi BP2 để kiểm tra khả năng bắt lỗi",["Thí nghiệm theo MLP-2 trang 40(a)","Bỏ φ′ → gradient check phát hiện sai","Phục hồi BP2 → kiểm tra lại đạt ngưỡng"],"Hinh_5_3_BP2_before_after","SV3 · 50 giây. Ghi rõ đây là lỗi cố ý tạo trong chẩn đoán, không giả lịch sử sinh viên mắc lỗi."),
        ("R1 — Kết quả xếp hạng trên test",["AP, ROC-AUC; PR/ROC mọi mô hình","Precision/Recall tại 0,1%;0,5%;1%","Không chọn lại mô hình sau khi xem test"],"Hinh_6_8_PR_ROC_main","SV4 · 60 giây. Dùng bảng test đầy đủ để đọc đúng số; hình mọi biến thể ở Hinh_6_4_PR_ROC."),
        ("R2 — Ngưỡng theo chi phí",["Cost = Amount_FN + c×(TP+FP)","c ∈ {2;5;10}; ngưỡng chọn ở validation","So sánh 0,5 / tối đa F1 / tối thiểu chi phí"],"Hinh_6_3_cost_threshold","SV2 · 60 giây. Đọc chi phí test từ Bang_6_7_test_cost_policies; không chọn cực tiểu trên test."),
        ("R3/R4 — Xác suất và nhu cầu nhãn",["Lấy mẫu dưới: p=βp_s/(βp_s−p_s+1)","AP và Brier đánh giá hai khía cạnh khác nhau","MLP: 10/25/50/100% nhãn, mỗi mức 5 seed","PCA normal-only: T² và SPE/Q"],"Hinh_6_5_labels_test","SV4 · 60 giây. Kèm reliability diagram trong tài liệu. Nhận xét từ số liệu, không hứa đường AP tăng đơn điệu."),
        ("Kết luận, lỗi dự đoán và giới hạn",[f"ΔAP MLP−LR = {delta.get('delta_AP','?')}",f"CI95% = [{delta.get('CI_low','?')}; {delta.get('CI_high','?')}]","Ít nhất 10 FP/FN: chi phí, Amount và vùng chồng lấn","Hai ngày dữ liệu, đặc trưng ẩn danh → cần giám sát và kiểm chứng thời kỳ mới"],"Hinh_6_7_confusion_matrix","SV3 · 45 giây. Trả lời đủ bốn câu hỏi nghiên cứu; mọi thành viên chuẩn bị giải thích phần khác của nhóm.")
    ]
    for number,(title,bullets,figure,notes) in enumerate(slides,1):
        slide=ppt.slides.add_slide(ppt.slide_layouts[6])
        background=slide.background.fill;background.solid();background.fore_color.rgb=RGBColor.from_string("F5F7FA")
        titlebox=slide.shapes.add_textbox(Inches(.5),Inches(.25),Inches(12.3),Inches(.8))
        p=titlebox.text_frame.paragraphs[0];p.text=title;p.font.size=Pt(28);p.font.bold=True;p.font.color.rgb=RGBColor.from_string("17365D")
        width=4.4 if figure else 11.7
        content=slide.shapes.add_textbox(Inches(.6),Inches(1.25),Inches(width),Inches(5.5)).text_frame
        content.word_wrap=True
        for i,text in enumerate(bullets):
            p=content.paragraphs[0] if i==0 else content.add_paragraph()
            p.text=text;p.font.size=Pt(21 if figure else 25);p.space_after=Pt(18)
        if figure:
            path=result/"figures"/f"{figure}.png"
            if path.exists():
                slide.shapes.add_picture(str(path),Inches(5.1),Inches(1.5),width=Inches(7.6))
        footer=slide.shapes.add_textbox(Inches(.6),Inches(7.05),Inches(12),Inches(.25)).text_frame.paragraphs[0]
        footer.text=f"Nhóm {cfg.group:02d} · SEED {cfg.seed} · Bản để nhóm kiểm tra                                      {number}/{len(slides)}"
        footer.font.size=Pt(10);footer.font.color.rgb=RGBColor.from_string("687987")
        slide.notes_slide.notes_text_frame.text=notes
    ppt.save(destination)
    return len(slides)
