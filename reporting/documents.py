from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from src.common import save_json


def read_json(result, name, default=None):
    path = Path(result)/f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def table_block(result, filename, columns=None, limit=10, title=None, skip=0, keep_models=None, decimals=None, formats=None):
    path = Path(result)/"tables"/f"{filename}.csv"
    if not path.exists():
        return {"title": title or filename, "rows": [["Chưa sinh kết quả. Không tự điền số liệu."]], "columns": ["Trạng thái"]}
    frame = pd.read_csv(path)
    if keep_models is not None:
        frame=frame[frame.model.isin(keep_models)]
    for column, spec in (formats or {}).items():
        if column in frame:
            frame[column]=frame[column].map(lambda value:format(value,spec))
    if columns:
        available = [name for name in columns if name in frame.columns]
        frame = frame[available].rename(columns=columns)
    return {"title": title or filename, "rows": list(frame.iloc[skip:skip+limit].fillna("").itertuples(index=False,name=None)), "columns": frame.columns.tolist(), "source": str(path), "total_rows": len(frame), "decimals": decimals}


def page(title, paragraphs=(), table=None, figure=None, note=None):
    return dict(title=title, paragraphs=list(paragraphs), table=table, figure=figure, note=note)


def f4(value):
    """Four-decimal display; reference computations retain float64 precision."""
    if isinstance(value, list):
        return "["+"; ".join(f4(item) for item in value)+"]"
    return f"{value:.4f}".replace(".",",") if isinstance(value, (int,float)) else str(value)


def write_docx(pages, destination, footer="Nhóm 06 · SEED 2032 · Bản làm việc cần nhóm xác nhận"):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = section.right_margin = Cm(2)
    section.left_margin = Cm(3)
    section.footer_distance = Cm(1)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(13)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)
    for style in ["Title", "Heading 1", "Heading 2", "Heading 3"]:
        doc.styles[style].font.name = "Times New Roman"
        doc.styles[style].font.color.rgb = RGBColor.from_string("17365D")
        doc.styles[style].font.size = Pt(16 if style in ("Title", "Heading 1") else 14)
    foot = section.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.add_run(footer+" | ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    foot._p.append(field)
    for i, spec in enumerate(pages):
        if i:
            doc.add_page_break()
        doc.add_heading(spec["title"], level=1)
        for text in spec.get("paragraphs", []):
            doc.add_paragraph(str(text))
        if spec.get("figure"):
            path, caption = spec["figure"]
            if Path(path).exists():
                doc.add_picture(str(path), width=Cm(15))
                paragraph = doc.add_paragraph(caption)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    run.italic = True
                    run.font.size = Pt(11)
            else:
                doc.add_paragraph("[Chờ hình: "+str(path)+"]")
        block = spec.get("table")
        if block:
            doc.add_paragraph(block["title"])
            table = doc.add_table(rows=1, cols=len(block["columns"]))
            table.style = "Table Grid"
            for j, value in enumerate(block["columns"]):
                table.rows[0].cells[j].text = str(value)
            for row in block["rows"]:
                cells = table.add_row().cells
                for j, value in enumerate(row):
                    if isinstance(value,float):
                        cells[j].text = f"{value:.{block['decimals']}f}" if block.get("decimals") is not None else f"{value:.6g}"
                    else:
                        cells[j].text = str(value)
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.line_spacing = 1.0
                        p.paragraph_format.space_after = Pt(2)
                        for run in p.runs:
                            run.font.name, run.font.size = "Times New Roman", Pt(11)
            if block.get("source"):
                p = doc.add_paragraph("Nguồn: "+Path(block["source"]).name+"; bảng đầy đủ nằm trong thư mục results.")
                p.paragraph_format.line_spacing = 1
                for run in p.runs:
                    run.font.size = Pt(10)
        if spec.get("note"):
            p = doc.add_paragraph(spec["note"])
            p.paragraph_format.space_before = Pt(8)
            for run in p.runs:
                run.italic = True
                run.font.color.rgb = RGBColor.from_string("7F3B08")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc.save(destination)
    return destination


def evidence_figure(result, filename, caption):
    return (Path(result)/"figures"/f"{filename}.png", caption)


def report_pages(result, cfg, team):
    result = Path(result)
    audit = read_json(result, "data_audit", {})
    choice = read_json(result, "frozen_choices", {})
    bootstrap = read_json(result, "paired_bootstrap_AP_difference", {})
    lp = read_json(result, "linear_separability", {})
    answers = read_json(result, "research_answers", {})
    result_notes=answers.get("report_notes",{})
    features = read_json(result, "feature_checks", {})
    linear_reference = read_json(result,"logistic_library_comparison",{})
    quantitative = read_json(result,"eda_quantitative_notes",{})
    review = "Nhóm tự viết phần phân tích bằng lời của mình, kiểm tra số liệu và trích dẫn trước khi nộp."
    cover = page("BÁO CÁO CHUYÊN ĐỀ — HỌC MÁY NÂNG CAO", [
        "TRƯỜNG ĐẠI HỌC ĐIỆN LỰC — KHOA CÔNG NGHỆ THÔNG TIN",
        "ĐỀ 1: PHÁT HIỆN GIAO DỊCH GIAN LẬN THẺ TÍN DỤNG",
        f"Mã nhóm: {cfg.group:02d} — SEED = {cfg.seed}",
        f"Giảng viên: {team['instructor']} — Lớp: {team['class']}",
        *[f"{i+1}. {member['name']} — {member['student_id']}" for i, member in enumerate(team["members"])],
        "BẢN LÀM VIỆC: dữ liệu và hình do mã sinh; phần phân tích, tính tay, cam đoan và chữ ký phải do nhóm hoàn thiện.",
        "Hà Nội, tháng 12 năm 2026"])
    front = [cover,
             page("Lời cam đoan và trạng thái bản thảo", ["[Nhóm tự viết lời cam đoan và ký sau khi kiểm tra thực tế.]", "Bản này tổ chức bằng chứng theo B1–B10 và R1–R4. Không dùng nội dung này để khai là báo cáo đã được nhóm tự viết và kiểm chứng khi chưa thực hiện.", "Khai báo AI ở Phụ lục C ghi rõ mã nguồn và công cụ hỗ trợ; không tự nhận các giá trị tính bằng mã là tính tay."]),
             page("Mục lục và bảng ký hiệu", ["Phần thân 34 trang: Chương 1 — 7 trang; Chương 2 — 5 trang; Chương 3 — 5 trang; Chương 4 — 5 trang; Chương 5 — 5 trang; Chương 6 — 6 trang; Kết luận — 1 trang. Nằm trong giới hạn 25–35 trang của đề.", "n: số mẫu; d: số đặc trưng; y∈{0,1}: nhãn logistic/MLP; y∈{−1,+1}: nhãn PLA; a_i: trọng số lớp; η: tốc độ học; μ: momentum; λ: L2; β: tỷ lệ giữ lớp hợp lệ; τ: ngưỡng.", "W_code = W_slide chuyển vị. Công thức trong mã theo dữ liệu mỗi mẫu một hàng. Danh mục 26 nhóm công thức và nguồn slide nằm trong docs/formulas.csv."])]
    body = []
    body.append(page("Chương 1. Bài toán và quyết định nghiệp vụ", ["Người sử dụng là bộ phận kiểm soát gian lận. Mô hình xếp hạng giao dịch để ưu tiên xác minh trong điều kiện ngân sách hữu hạn.", "Bỏ sót gây mất số tiền giao dịch; mỗi cảnh báo tốn c đơn vị tiền xác minh. AP là chỉ số chính; ngưỡng cuối chọn theo chi phí trên validation.", "(6.2) Cost(τ)=Σ Amount của giao dịch gian lận bị bỏ sót + c×tổng số cảnh báo, c∈{2,5,10}."],figure=evidence_figure(result,"Hinh_1_5_pipeline","Hình 1.1. Quy trình học/chọn/khóa/đánh giá; biểu diễn lại theo FT trang 24–31."), note=review))
    body.append(page("1.2. Dữ liệu và nguồn gốc", [f"Dữ liệu gốc: {audit.get('raw_rows','?')} giao dịch, {audit.get('raw_fraud','?')} gian lận. ULB/Worldline, hai ngày tháng 9/2013; nguồn tải OpenML 1597, nguồn gốc Kaggle.", f"SHA-256 CSV: {audit.get('source_sha256','chưa có')}", "Time là giây từ giao dịch đầu, Amount là đơn vị tiền của bộ dữ liệu, V1–V28 là thành phần đã ẩn danh, Class là nhãn. Không có mã chủ thẻ hoặc mã cửa hàng."], table=table_block(result,"Bang_1_2_data_dictionary", {"name":"Biến","unit":"Đơn vị","scale":"Thang đo"},8,"Bảng 1.1. Trích từ điển dữ liệu; CSV có đủ 31 biến"), note=review))
    body.append(page("1.3. Khảo sát dữ liệu", [quantitative.get("labels", "EDA dùng train; mỗi hình cần nhận xét định lượng."), "Bốn hình EDA 1.2–1.5 mô tả nhãn, Amount, mật độ thời gian và tương quan."], figure=evidence_figure(result,"Hinh_1_1_labels","Hình 1.2. Phân bố nhãn train; số liệu do src.experiments.eda sinh."), note=review))
    body.append(page("1.4. Tiền xử lý và chia tập", [f"Loại {audit.get('duplicates_removed','?')} dòng trùng hoàn toàn; còn {audit.get('clean_rows','?')} dòng, {audit.get('clean_fraud','?')} gian lận. Giữ lần xuất hiện đầu rồi sắp xếp Time ổn định.", "Chia 60/20/20 theo thứ tự thời gian. Z-score, PCA, LDA và chọn biến chỉ fit train; validation chọn mô hình và ngưỡng; test chỉ đánh giá cấu hình đã khóa.", "Cửa sổ 5 phút chỉ tính giao dịch có thời gian nhỏ hơn giao dịch hiện tại; các bản ghi cùng Time không nhìn nhau."], table=table_block(result,"Bang_1_1_split_counts", {"split":"Tập","n":"Số mẫu","fraud":"Gian lận","fraud_rate":"Tỷ lệ"},3,"Bảng 1.2. Quy mô và nhãn từng tập"), note=review))
    body.append(page("Chương 2. Logistic và suy dẫn weighted BCE", ["(2.1) z=xᵀw+b; p=σ(z)=1/(1+exp(−z)).", "(2.2) J=−Σ a_i[y_i ln p_i+(1−y_i)ln(1−p_i)]/n +(λ/2)||w||², a_i=n/(2n_yi). Bias không chịu L2.", "(2.3) ∂ell/∂p=−a[y/p−(1−y)/(1−p)]; ∂p/∂z=p(1−p). Nhân và rút gọn được ∂ell/∂z=a(p−y).", "(2.4) ∇wJ=Xᵀ[a⊙(p−y)]/n+λw; ∂J/∂b=Σa(p−y)/n.", "Đối chiếu GD-TH trang 40–43; MLP-2 trang 10–11. Nhóm tự trình bày các bước đại số, không chỉ chép công thức cuối."], note=review))
    body.append(page("2.2. Các thuật toán tối ưu", ["(2.5) θ←θ−ηg. Batch dùng toàn train; SGD dùng một mẫu; mini-batch lấy trung bình một lô.", "(2.6) Trong mã: v←μv+g, θ←θ−ηv. Slide dùng u←μu+ηg, θ←θ−u. Với η cố định, u=ηv nên hai quy ước tương đương.", "Epoch là một lượt qua dữ liệu, khác số lần cập nhật. So sánh tốc độ hội tụ phải ghi cả đại lượng trục ngang và ngân sách tính toán.", "Nguồn: GD-LT trang 23,33,40–41; GD-TH trang 28–35. Thí nghiệm có cùng khởi tạo 0 và eta khi đối chiếu optimizer."], note=review))
    body.append(page("2.3. Perceptron, Pocket và khả tách", ["(2.7) Với x̃=(x,1), g=w̃ᵀx̃. Mẫu sai khi yg≤0, kể cả g=0. Cập nhật w̃←w̃+ηyx̃.", "J_P=Σ_{yg≤0}(−yg); hàm không phạt mẫu đúng nằm sát biên. Giới hạn của biên tuyến tính được minh họa bằng XOR.", "Pocket kiểm tra nghiệm sau từng lần cập nhật và giữ nghiệm ít lỗi train nhất. Mã đếm lỗi theo khối và dừng đếm sớm nếu đã đủ chứng minh ứng viên không thể tốt hơn.", "Khả tách được kiểm tra bởi y_i(wᵀx_i+b)≥1. Tập con bất khả thi chứng minh toàn tập bất khả thi; nghiệm khả thi phải được kiểm tra trên mọi ràng buộc gốc.", "Nguồn: PLA-2 trang 8,11,17–25,46–51."], note=review))
    body.append(page("2.4. MLP và BP1–BP4", ["(2.9) Slide: Z=AW_slideᵀ+b. Mã lưu W_code=W_slideᵀ và tính Z=AW_code+b. Chuyển vị là quy ước lưu trữ, không đổi mô hình.", "(2.10) BP1: Δᴸ=a⊙(P−Y)/m cho mini-batch m mẫu có trọng số.", "(2.11) BP2: Δˡ⁻¹=(ΔˡW_codeˡᵀ)⊙φ′(Zˡ⁻¹).", "(2.12) BP3/BP4: ∇W=AᵀΔ+λW; ∇b=Σ_hàng Δ. Gradient bias không có L2.", "Đối chiếu MLP-1 trang 27–29 và MLP-2 trang 13–17,35. Mã dùng sigmoid/ReLU ở tầng ẩn, sigmoid ở đầu ra."], figure=evidence_figure(result,"Hinh_2_1_activation_derivatives","Hình 2.1. Hàm kích hoạt và đạo hàm; cần phân tích vùng bão hòa và điểm gãy."), note=review))
    body.append(page("2.5. Đặc trưng, giảm chiều và chỉ số", ["(3.2) Fisher=(μ₁−μ₀)²/(σ₁²+σ₀²), phương sai chia n như FT trang 18. PCA dùng hiệp phương sai chia n−1 theo đề.", "(3.5) PCA tìm trị riêng của hiệp phương sai, chọn thành phần theo phương sai và validation; LDA dùng SW, SB để tối đa phân biệt lớp.", "(6.1) Precision=TP/(TP+FP); Recall=TP/(TP+FN); AP=Σ(R_k−R_k−1)P_k. AP tính bằng average_precision_score, không thay bằng diện tích hình thang PR.", "(6.4) Brier=mean((p−y)²). Chỉ số xếp hạng tốt không bảo đảm xác suất đáng tin hay chi phí thấp.", "PCA/LDA chưa có slide riêng trong bộ FT 4.1–4.3; nhóm đọc [1]–[3] theo đề trước khi bổ sung trích dẫn trang cụ thể."], note=review))
    body.append(page("Chương 3. Phân tích đặc trưng", [quantitative.get("fisher", "Fisher chỉ dùng nhãn train; các V đã ẩn danh."), "Ma trận tương quan ở Hình 1.5 hỗ trợ nhận xét dư thừa; không gán ý nghĩa hành vi gốc cho tên V."], figure=evidence_figure(result,"Hinh_3_2_fisher_ranking","Hình 3.1. Xếp hạng Fisher từ dữ liệu nhóm 06; tham khảo cách đọc ở FT trang 12."), note=review))
    body.append(page("3.2. Sáu đặc trưng mới", ["Không dùng RFM từng khách vì ULB không có CustomerID. Time=0 ở nửa đêm là giả định, không phải metadata đã xác nhận."], table=table_block(result,"Bang_3_3_new_features", {"name":"Tên biến","formula":"Công thức","fisher":"Fisher"},6,"Bảng 3.1. Sáu đặc trưng mới và Fisher; ý nghĩa đầy đủ trong CSV"), figure=evidence_figure(result,"Hinh_3_3_amount_before_after","Hình 3.2. Amount trước/sau log1p; nguồn mã và thống kê trong artifact_index.json."), note=review))
    body.append(page("3.3. PCA và phương sai giải thích", [f"PCA được tự cài bằng eigh. Sai khác trị riêng lớn nhất so sklearn: {features.get('pca_eigen_max_abs_error','?')}; k đạt 95% phương sai: {features.get('pca_k95','?')}; k chọn theo validation: {features.get('pca_selected_k','?')}.", "Chuẩn hóa đầu vào vì Amount, Time và các V khác thang đo. Phân tích PCA thêm khi các V đã là thành phần chính phải dựa vào kết quả thực nghiệm, không mặc định có lợi."], figure=evidence_figure(result,"Hinh_3_1_pca_variance","Hình 3.3. Phương sai giải thích và tích lũy trên augmented train."), note=review))
    body.append(page("3.4. Loadings, LDA và chọn đặc trưng", [quantitative.get("loadings", "Diễn giải ít nhất hai thành phần qua hệ số tải."), "LDA hai lớp tạo một chiều phân biệt lớp; PCA giữ phương sai chung.", f"Phương pháp chọn biến được khóa: {features.get('selected_family','?')}. Hai họ đã thử là lọc Fisher/tương quan và nhúng L1."], table=table_block(result,"Bang_3_4_pca_loadings", {"feature":"Biến","PC1_loading":"PC1","PC2_loading":"PC2"},10,"Bảng 3.2. Trích loadings; CSV chứa toàn bộ biến"), note=review))
    body.append(page("3.5. So sánh năm biểu diễn", ["Logistic và MLP dùng cùng cách chia, lần lượt học trên gốc; gốc+mới; PCA; chọn biến; LDA. CI95% theo bootstrap trên validation.", "Hiện tượng Hughes: thêm chiều có thể tăng phương sai ước lượng khi số mẫu gian lận hữu hạn. Số chiều tăng không bảo đảm AP tăng; đối chiếu bảng và learning curve."], table=table_block(result,"Bang_3_9_feature_comparison_CI", {"model":"Mô hình","variant":"Biểu diễn","dimension":"d","AP":"AP val","CI_low":"CI thấp","CI_high":"CI cao"},10,"Bảng 3.3. AP validation và CI95% theo biểu diễn"), note=review))
    body.append(page("Chương 4. So sánh các bộ tối ưu", ["Bốn thuật toán dùng cùng subset train, cùng trọng số lớp, L2, khởi tạo 0 và eta. Số bước cập nhật cần tới cùng mức loss được ghi trong Bảng 4.1."],table=table_block(result,"Bang_4_1_optimizer_summary",{"optimizer":"Tối ưu","updates":"Updates","updates_to_target":"Tới đích","seconds":"Giây"},4,"Bảng 4.1. Tốc độ theo ngân sách cập nhật và thời gian"), figure=evidence_figure(result,"Hinh_4_1_optimizers","Hình 4.1. Loss theo số cập nhật; không đánh đồng epoch và update."), note=review))
    body.append(page("4.2. Tốc độ học và các lần thử chưa đạt", ["Thử eta=0,001;0,01;0,1;1, có/không z-score. Giữ cả đường dao động/loss lớn; nhật ký ghi triệu chứng thực tế thay vì gán trước kết quả."],table=table_block(result,"Bang_4_1_optimizer_summary",{"normalized":"Z-score","learning_rate":"Eta","final_loss":"Loss cuối"},8,"Bảng 4.2. Các lần thử tốc độ học",skip=4), figure=evidence_figure(result,"Hinh_4_2_learning_rates","Hình 4.2. Ảnh hưởng eta và chuẩn hóa; đọc trục log và giá trị bị cắt trên hình."), note=review))
    body.append(page("4.3. Kiểm chứng logistic và đối chứng", ["Gradient weighted BCE+L2 được so với sai phân trung tâm float64; ngưỡng yêu cầu 10⁻⁶. Bias không được cộng L2.", "Đối chứng sklearn dùng C=1/(λn), cùng sample weights. Custom dừng bằng AP validation; LBFGS tối ưu loss train chặt hơn. Phải phân tích sai khác nếu vượt 0,005.",f"AP validation custom={linear_reference.get('custom_validation_AP','?')}; sklearn={linear_reference.get('reference_validation_AP','?')}. Objective train tương ứng: {linear_reference.get('custom_training_objective','?')} và {linear_reference.get('reference_training_objective','?')}. Norm gradient tương ứng: {linear_reference.get('custom_gradient_norm','?')} và {linear_reference.get('reference_gradient_norm','?')}."], table=table_block(result,"Bang_4_6_curvature", {"representation":"Dữ liệu","condition_number_at_zero":"Cond(H0)","lambda_max_H_at_zero":"λmax(H0)"},2,"Bảng 4.3. Chẩn đoán độ cong tại khởi tạo"), note=review))
    body.append(page("4.4. PLA, Pocket và thứ tự mẫu", [f"Kết quả LP: {lp.get('conclusion','chưa có')}; số ràng buộc toàn train: {lp.get('n_constraints','?')}, số dùng trong chứng cứ: {lp.get('n_constraints_used','?')}.", "Số lỗi train bị lớp đa số chi phối. Pocket giảm số lỗi được đo nhưng không tự động tối ưu AP; phải đối chiếu validation và ngân sách cảnh báo."], figure=evidence_figure(result,"Hinh_4_3_pla_pocket","Hình 4.3. PLA cuối mỗi epoch và Pocket tốt nhất qua mọi cập nhật; trung bình các seed."), note=review))
    body.append(page("4.5. Biên quyết định và tính bất biến eta", ["Với w0=0 và eta dương cố định, về đại số các trọng số chỉ thay đổi tỷ lệ nếu chuỗi cập nhật giống nhau. Báo cáo cả sai khác do dấu và làm tròn nếu có.", "Hai mô hình minh họa dưới đây được huấn luyện riêng trên hai biến Fisher mạnh nhất; không lấy lát cắt tùy ý của mô hình nhiều chiều làm bằng chứng."], figure=evidence_figure(result,"Hinh_4_4_decision_regions","Hình 4.4. Pocket và MLP: biên tuyến tính so với biên phi tuyến."), note=review))
    body.append(page("Chương 5. Thiết kế và huấn luyện MLP", [f"Cấu hình chọn bằng validation: {choice.get('MLP_settings','chưa có')}. Biểu diễn đầu vào được chọn: {choice.get('selected_MLP_representation','?')}.", "Mini-batch phân tầng bảo đảm hai lớp, mỗi mẫu một lần trong epoch. Khi nhãn dương ít, giảm số batch để không vô tình oversampling thêm trên BCE có trọng số."], table=table_block(result,"Bang_5_1_mlp_ablation", {"experiment":"Thử nghiệm","hidden":"Tầng ẩn","val_AP":"AP val"},8,"Bảng 5.1. Trích các cấu hình đã thử, gồm cả cấu hình kém"), note=review))
    body.append(page("5.2. Kiểm tra gradient và sửa lỗi BP2", ["Kiểm tra từng ma trận W và từng vector b trên hai kiến trúc, có mạng hai tầng ẩn, dùng float64. ReLU phải được kiểm tra tại điểm khả vi.", "Thí nghiệm chủ động bỏ phi prime ở BP2 được yêu cầu ở MLP-2 trang 40(a). Gắn nhãn đây là lỗi cố ý tạo, rồi phục hồi công thức đúng và kiểm tra lại."], figure=evidence_figure(result,"Hinh_5_3_BP2_before_after","Hình 5.1. Gradient check: bản đúng, bản thiếu đạo hàm kích hoạt, bản phục hồi."), note=review))
    body.append(page("5.3. Khởi tạo, đối xứng và gradient biến mất", ["So sánh 0/hằng số với Xavier/He, sigmoid với ReLU, ba cấu hình rộng/sâu. Không xóa các thử nghiệm không tốt khỏi bảng.", "MLP-2 trang 40(d) gợi ý chẩn đoán qua mạng sâu. Hình dưới dùng dữ liệu train, cùng seed và không có L2 để không che mất gradient dữ liệu."], figure=evidence_figure(result,"Hinh_5_4_vanishing_gradient","Hình 5.2. Chuẩn gradient theo tầng tại khởi tạo của hai cấu hình mạng sâu."), note=review))
    body.append(page("5.4. L2, dừng sớm và quá khớp", ["So sánh SGD mini-batch và momentum; L2=0,0,0001,0,001; bật/tắt early stopping. Checkpoint chọn bằng AP validation, không dùng test.", "Theo dõi khi train loss giảm nhưng validation loss tăng hoặc AP ngừng cải thiện; đây là dấu hiệu cần phân tích cùng thay đổi phân bố thời gian."], figure=evidence_figure(result,"Hinh_5_2_learning_curves","Hình 5.3. Learning curve của MLP được chọn trên full train."), note=review))
    body.append(page("5.5. Đối chứng và giới hạn thực nghiệm", ["Đối chứng cùng kiến trúc/activation, SGD hoặc momentum, L2 và validation ngoài theo thời gian. Khác biệt He/Xavier so Glorot và cách chuẩn hóa trọng số theo batch được công bố.", "Các thí nghiệm phụ dùng tối đa 20.000 mẫu phân tầng; mô hình cuối và thí nghiệm thiếu nhãn dùng full tập tương ứng. Giữ nguyên test.", "Đích tái lập: CPU, tối đa 60 phút không kể tải dữ liệu; thời gian đo nằm trong run_manifest.json."], table=table_block(result,"Bang_5_3_library_comparison", {"model":"Mô hình","variant":"Biểu diễn","val_AP":"AP val"},2,"Bảng 5.2. Đối chứng thư viện trên validation"), note=review))
    body.append(page("Chương 6. Kết quả test đã khóa", ["Mô hình và ngưỡng đã chọn trên validation trước test; không chọn lại theo bảng này. Mô hình cơ sở luôn đoán hợp lệ và logistic biến gốc được giữ để so sánh. CI 95% dùng 1.000 bootstrap."], table=table_block(result,"Bang_6_5_test_all_models", {"model":"Mô hình","AP":"AP","ROC_AUC":"ROC-AUC"},30,"Bảng 6.1. AP và ROC-AUC của mọi mô hình đã khóa"), note=review))
    body.append(page("6.2. R1 — Xếp hạng khi mất cân bằng", [result_notes.get("R1","Báo cáo AP/ROC-AUC và Precision/Recall tại ngân sách 0,1%;0,5%;1%."),"Phụ lục D.4–D.5 có bảng Precision/Recall của mọi mô hình; D.6 có toàn bộ CI95%."], figure=evidence_figure(result,"Hinh_6_4_PR_ROC","Hình 6.1. PR và ROC trên cùng tập test; chú ý số liệu AP thay vì accuracy."), note=review))
    body.append(page("6.3. R2 — Ngưỡng theo chi phí", ["So sánh 0,5, ngưỡng tối đa F1 và tối thiểu chi phí; chọn bằng validation. Mọi cảnh báo đều chịu phí c. Chi phí tối thiểu trên validation không bảo đảm nhỏ nhất trên test. Ngưỡng chính xác lưu đủ chữ số trong CSV."], table=table_block(result,"Bang_6_11_cost_policy_compact", {"model":"Mô hình","c":"c","tau_cost":"τ cost ≈","cost_at_0.5":"Cost 0.5","cost_at_F1":"Cost F1","cost_at_cost_threshold":"Cost τ"},6,"Bảng 6.2. Chi phí test tại ba chính sách đã khóa",formats={"tau_cost":".12g"}), figure=evidence_figure(result,"Hinh_6_3_cost_threshold","Hình 6.2. Đường chi phí trên validation theo ngưỡng và c; dùng để khóa ngưỡng."), note=review))
    body.append(page("6.4. R3 — Mất cân bằng và xác suất", ["Trọng số lớp, lấy mẫu dưới và lấy mẫu trên so sánh trên cùng logistic/cùng validation; beta thực tế từ train.",result_notes.get("R3","Đối chiếu AP, Brier trước/sau hiệu chỉnh; không mặc định hiệu chỉnh luôn tốt.")], figure=evidence_figure(result,"Hinh_6_6_test_reliability","Hình 6.3. Reliability trên test; mọi phép học và hiệu chỉnh xác định trước từ train/validation."), note=review))
    body.append(page("6.5. R4 — Bất thường, thiếu nhãn và phân tích lỗi", [result_notes.get("R4","PCA normal-only tính riêng T²/SPE; k/ngưỡng chọn từ validation."),result_notes.get("labels","Mỗi mức nhãn gian lận lặp 5 seed; positive chưa chọn bị loại khỏi train.")], figure=evidence_figure(result,"Hinh_6_5_labels_test","Hình 6.4. AP test theo tỷ lệ nhãn dương; trung bình ± độ lệch chuẩn qua các seed."), note=review))
    body.append(page("Kết luận và hướng phát triển", answers.get("paragraphs", [
        f"Câu 1 — Khả tách: kết quả LP là {lp.get('conclusion','chưa có')}. Nhóm giải thích hệ quả với PLA và lý do Pocket cần thiết.",
        f"Câu 2 — MLP so logistic: ΔAP={bootstrap.get('delta_AP','chưa có')}; CI95%=[{bootstrap.get('CI_low','?')}; {bootstrap.get('CI_high','?')}]. Kết luận phải xét CI của chênh lệch, không đặt trước mô hình thắng.",
        "Câu 3 — Ngưỡng chi phí so F1: dùng Bảng 6.2 và số tiền bỏ sót/số cảnh báo để giải thích sự khác nhau theo c.",
        "Câu 4 — PCA/LDA: dùng Bảng 3.3 và loadings để trả lời khi V1–V28 đã là thành phần chính."])+[
        "Hạn chế: dữ liệu chỉ hai ngày, đặc trưng ẩn danh, không có CustomerID; CI điều kiện theo tỷ lệ nhãn quan sát. Theo dõi AP/Recall theo ngân sách, chi phí, trôi dữ liệu và hiệu chỉnh khi có nhãn mới."], note=review))
    # The extra evidence requested from the lecture notes fits the assignment's
    # 25–35 page limit while retaining four distinct EDA figures in the report.
    body[3:3]=[
        page("1.3.1. Amount và các giao dịch ở đuôi phân bố",[quantitative.get("amount", "Phân tích trung vị Amount giữa hai lớp trên train."),"Biến đổi log1p giảm lệch nhưng vẫn giữ Amount gốc trong so sánh và tính chi phí."],figure=evidence_figure(result,"Hinh_1_2_amount","Hình 1.3. Phân bố log1p(Amount) theo lớp; các giao dịch ở đuôi được giữ."),note=review),
        page("1.3.2. Mật độ giao dịch và giả định thời gian",[quantitative.get("time", "Time là giây từ giao dịch đầu, không xác nhận giờ địa phương."),"Mốc 0 giờ của sin/cos là giả định. Cửa sổ 5 phút chỉ dùng t_j<t, loại cả giao dịch cùng Time."],figure=evidence_figure(result,"Hinh_1_3_time_density","Hình 1.4. Số giao dịch theo các khoảng một giờ tương đối trên train."),note=review),
        page("1.3.3. Tương quan và các thành phần đã ẩn danh",[quantitative.get("correlation", "Tập train theo thời gian có thể không giữ tương quan bằng 0 của PCA nguồn."),"V1–V28 đã ẩn danh. Mean và variance thực tế được lưu trong Bang_3_1_V_component_checks.csv."],figure=evidence_figure(result,"Hinh_1_4_correlation","Hình 1.5. Ma trận Pearson trên train; thống kê được tính trước khi mở test."),note=review)]
    body.insert(len(body)-1,page("6.6. Khoảng tin cậy và các sai lầm dự đoán",["CI từ 1.000 bootstrap ghép cặp. Ma trận dùng ngưỡng chi phí c=5 trên validation. Phụ lục D.3 có 10 lỗi thật; không suy nhân quả từ V ẩn danh."],table=table_block(result,"Bang_6_6_test_AP_confidence", {"model":"Mô hình","AP":"AP","CI_low":"CI thấp","CI_high":"CI cao"},8,"Bảng 6.3. CI 95% các họ mô hình chính",keep_models=["Majority","Logistic_original","Logistic","PLA","Pocket","MLP","PCA_T2","PCA_SPE"]),figure=evidence_figure(result,"Hinh_6_7_confusion_matrix","Hình 6.5. Ma trận nhầm lẫn MLP tại ngưỡng đã khóa; số đếm và tỷ lệ trong lớp."),note=review))
    assert len(body) == 34
    figure_lines=[spec["figure"][1] for spec in body if spec.get("figure")]
    table_lines=[spec["table"]["title"] for spec in body if spec.get("table")]
    front.extend([page("Danh mục hình trong phần thân",figure_lines),page("Danh mục bảng trong phần thân",table_lines)])
    bibliography = [page("Tài liệu tham khảo và việc nhóm cần xác nhận", [
        "[1] Đinh Mạnh Tường (2015). Học máy: các kỹ thuật cơ bản và hiện đại. NXB Đại học Quốc gia Hà Nội.",
        "[2] K. Fukunaga (1990). Introduction to Statistical Pattern Recognition, 2nd ed. Academic Press.",
        "[3] S. Boyd and L. Vandenberghe (2004). Convex Optimization. Cambridge University Press.",
        "[4] A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE SSCI, pp. 159–166, DOI: 10.1109/SSCI.2015.33.",
        "Các mục [1]–[4] theo đề; nhóm phải đọc và ghi đúng chương/mục/trang đã sử dụng. Bản này không tự nhận nhóm đã đọc các sách chưa cung cấp."]),
        page("Nguồn bài giảng và dữ liệu", [*[f"[{alias}] {filename} — {description}." for alias, (filename, description) in __import__('reporting.catalog',fromlist=['LECTURES']).LECTURES.items()], "ULB/Worldline, Credit Card Fraud Detection, OpenML 1597; liên kết gốc, ngày tải và hash trong data/download_manifest.json."])]
    hand = read_json(result,"Phu_luc_A_computed_reference",{})
    hlog, hnet, hred = (hand.get(name,{}) for name in ["logistic","mlp","pca_lda"])
    appendices = [
        page("Phụ lục A.1 — Mẫu và logistic", [f"SEED={cfg.seed}; hai biến: {hand.get('feature_names','chưa có')}; thứ tự +,−,+,−,+,− theo rng.choice của đề. Đây là tham chiếu bằng máy để nhóm tự tính độc lập; giữ đủ chữ số trong phép tính rồi trình bày 4 số lẻ.", f"w=b=0; η=0,1; BCE không trọng số, không L2. p⁰=(0,5,…,0,5), J⁰={f4(hlog.get('loss_initial'))}.", f"∇J=X̃ᵀ(p−y)/6={f4(hlog.get('gradient'))}; (w,b)¹=−0,1∇J={f4(hlog.get('new_parameters'))}.",f"p¹={f4(hlog.get('prediction_after'))}; J¹={f4(hlog.get('loss_after'))}. Sai khác công thức độc lập với lõi: {hlog.get('independent_core_max_abs_error','?')}."],table=table_block(result,"Bang_A_1_six_samples", {"source_row":"Dòng gốc","label":"y","x1":"x1","x2":"x2"},6,"Bảng A.1. Sáu mẫu được quy định",decimals=4)),
        page("Phụ lục A.2 — Một epoch PLA", ["Khởi tạo (w1,w2,b)=0, η=1; g=wᵀx+b. Nếu yg≤0, cộng ηy(x1,x2,1); nếu không thì giữ nguyên. Bảng là tham chiếu máy, không phải bằng chứng nhóm đã tính tay."],table=table_block(result,"Bang_A_2_pla_updates", {"step":"Bước","g":"g","y_g":"yg","update":"Cập nhật","w1":"w1","w2":"w2","bias":"b"},6,"Bảng A.2. Tham chiếu từng bước PLA",decimals=4)),
        page("Phụ lục A.3 — Mạng 2–2–1", ["Tham chiếu máy B7.2: sigmoid, W1 theo hàng nơron [[0,2;−0,3],[0,4;0,1]], b1=0, w2=[0,5;−0,6], b2=0, η=0,5. Nhóm tự ghi phép tính trước khi đối chiếu.", f"z1={f4(hnet.get('z1'))}; a1=σ(z1)={f4(hnet.get('a1'))}; z2={f4(hnet.get('z2'))}.",f"p=σ(z2)={f4(hnet.get('prediction'))}; J=BCE={f4(hnet.get('loss'))}.",f"δ2=p−y={f4(hnet.get('delta2'))}; δ1=(w2δ2)⊙a1(1−a1)={f4(hnet.get('delta1'))}.",f"∇W1=δ1xᵀ={f4(hnet.get('dW1'))}; ∇b1=δ1. ∇w2=δ2a1={f4(hnet.get('dw2'))}; ∇b2={f4(hnet.get('db2'))}.",f"W1 mới={f4(hnet.get('W1_new'))}; b1 mới={f4(hnet.get('b1_new'))}.",f"w2 mới={f4(hnet.get('w2_new'))}; b2 mới={f4(hnet.get('b2_new'))}; J mới={f4(hnet.get('loss_after'))}.",f"Sai phân trung tâm ∂J/∂W1[0,0]={f4(hnet.get('finite_difference_dW1_00'))}, ε=10⁻⁵; sai khác với lõi={hnet.get('independent_core_max_abs_error','?')}. Giá trị đầy đủ nằm trong JSON tham chiếu."]),
        page("Phụ lục A.4 — PCA và LDA", ["Tham chiếu máy trên 6×2 mẫu A.1. Nhóm tự tính độc lập; covariance chia n−1; dấu vector riêng để phần tử có trị tuyệt đối lớn nhất dương.",f"Mean={f4(hred.get('mean'))}; C={f4(hred.get('covariance'))}.",f"Trị riêng={f4(hred.get('eigenvalues'))}; vector riêng theo cột={f4(hred.get('eigenvectors_columns'))}.",f"Tỷ lệ phương sai={f4(hred.get('explained_variance_ratio'))}; chiếu mẫu đầu={f4(hred.get('first_projection'))}.",f"m+={f4(hred.get('m_positive'))}; m−={f4(hred.get('m_negative'))}; SW={f4(hred.get('SW'))}.",f"Ridge cộng SW: {f4(hred.get('ridge'))}; w∝(SW+ridge·I)⁻¹(m+−m−), chuẩn hóa đơn vị: {f4(hred.get('lda_direction'))}.",f"Chiếu sáu mẫu LDA={f4(hred.get('lda_projection'))}. Sai khác khi đối chiếu bài tính tay phải ≤10⁻⁴."]),
        page("Phụ lục B — Phân công và đóng góp", ["Nhóm điền tỷ lệ dựa trên công việc và commit thực tế, tổng 100%. Không tạo chữ ký hoặc lịch sử đóng góp giả."],table={"title":"Bảng B.1. Thành viên và ký xác nhận","columns":["Họ tên","Mã SV","Công việc","% / ký"],"rows":[[m["name"],m["student_id"],m["role"],"[Điền/ký]"] for m in team["members"]]}),
        page("Phụ lục C — Khai báo sử dụng AI", ["Công cụ: Codex trong phiên làm việc này; phiên bản mô hình không được giao diện xác nhận. Phạm vi: hỗ trợ lập kế hoạch, sinh mã NumPy/pipeline, kiểm thử, chẩn đoán lỗi, tổng hợp bằng chứng và tạo khung tài liệu.", "Mã được AI hỗ trợ gồm cả phần lõi bắt buộc tự cài. Vì vậy nhóm phải kiểm tra quy định mục 7, tự hiểu và tự thực hiện phần được giảng viên yêu cầu; không đổi nhãn thành mã hoàn toàn do sinh viên tự viết.", "[Nhóm điền người dùng, ngày sử dụng, phần đã tự đọc/tính/kiểm chứng, điều chỉnh và ký cam kết trung thực.]", "Tính tay: các tệp hiện có là tham chiếu do máy tính; chưa thay thế bài tính tay độc lập của nhóm."]),
        page("Phụ lục D.1 — Chạy lại và bảng truy vết", [f"Lệnh: python run_all.py --group {cfg.group}. Seed suy ra là {cfg.seed}.", "Môi trường và thời gian trong environment.json và run_manifest.json. Tải dữ liệu bằng python data/download_data.py; không đưa CSV/ARFF vào hồ sơ nén.", "Bảng truy vết đầy đủ: results/N06/tables/Phu_luc_D_truy_vet.csv. Mỗi dòng có tên tệp, mã tiêu chí, caption, hàm sinh và SHA-256.", "Bảng kiểm 42 mục và 26 nhóm công thức: docs/DANH_MUC_BAO_CAO_N06.xlsx. Kiểm tra mọi kết quả bằng đường dẫn tương ứng."]),
        page("Phụ lục D.2 — Lỗi phát triển và thí nghiệm chưa đạt", ["Lỗi đã gặp: finite difference tại điểm gãy ReLU; LP toàn tập vượt bộ nhớ. Cách khắc phục và phép kiểm chứng được ghi trong development_issue_log.json.", "Lỗi được chủ động tạo: bỏ phi prime ở BP2, phát hiện qua gradient check, sau đó phục hồi. Không mô tả nó như lỗi lịch sử thực tế của sinh viên.", "Các cấu hình kém thực tế: xem Bang_4_7_failed_trial_log.csv và Bang_5_8_successful_and_unsuccessful_trials.csv. Báo cáo triệu chứng → bằng chứng → nguyên nhân khả dĩ → thay đổi → kết quả sau thay đổi."]),
        page("Phụ lục D.3 — Kiểm tra các dự đoán sai", ["Chọn năm FN có Amount lớn nhất, năm FP có score cao nhất; bổ sung lỗi khác nếu một nhóm có ít hơn năm. Không huấn luyện lại sau test.",result_notes.get("errors","Phân nhóm bằng bằng chứng trong bảng CSV đầy đủ.")],table=table_block(result,"Bang_6_10_error_audit", {"source_row":"Dòng gốc","Amount":"Amount","actual":"y","score":"Score","error":"Lỗi"},10,"Bảng D.1. Mười dự đoán sai thật")),
        page("Phụ lục D.4 — Precision/Recall theo ngân sách (1/2)",["P và R tại 0,1%; 0,5%; 1% giao dịch có score cao nhất. Số cảnh báo tương ứng 57, 284 và 568; hòa điểm dùng thứ tự ổn định như mã."],table=table_block(result,"Bang_6_5_test_all_models",{"model":"Mô hình","precision_0.1pct":"P 0.1%","recall_0.1pct":"R 0.1%","precision_0.5pct":"P 0.5%","recall_0.5pct":"R 0.5%","precision_1pct":"P 1%","recall_1pct":"R 1%"},12,"Bảng D.2. Chỉ số theo ngân sách — 12 mô hình đầu")),
        page("Phụ lục D.5 — Precision/Recall theo ngân sách (2/2)",["Tiếp Bảng D.2; cùng tập test, không thay đổi ngân sách hoặc mô hình sau khi xem kết quả."],table=table_block(result,"Bang_6_5_test_all_models",{"model":"Mô hình","precision_0.1pct":"P 0.1%","recall_0.1pct":"R 0.1%","precision_0.5pct":"P 0.5%","recall_0.5pct":"R 0.5%","precision_1pct":"P 1%","recall_1pct":"R 1%"},12,"Bảng D.3. Chỉ số theo ngân sách — các mô hình còn lại",skip=12)),
        page("Phụ lục D.6 — CI95% của mọi mô hình",["1.000 bootstrap ghép cặp, phân tầng theo nhãn; CI điều kiện theo tỷ lệ gian lận quan sát. So sánh MLP−logistic dùng CI riêng của chênh lệch tại Kết luận."],table=table_block(result,"Bang_6_6_test_AP_confidence",{"model":"Mô hình","AP":"AP","CI_low":"CI thấp","CI_high":"CI cao"},30,"Bảng D.4. AP và CI95% trên test"))]
    from reporting.slide_review import enhance_report
    from reporting.catalog import ITEMS,FORMULAS
    body,appendices=enhance_report(body,appendices,result)
    assert len(body)==35 and len(appendices)<=15
    front[2]["paragraphs"][0]="Phần thân 35 trang: Chương 1 — 7; Chương 2 — 5; Chương 3 — 5; Chương 4 — 6; Chương 5 — 5; Chương 6 — 6; Kết luận — 1. Phụ lục 15 trang, trong giới hạn đề."
    front[2]["paragraphs"][2]=f"W_code=W_slide chuyển vị. Danh mục {len(FORMULAS)} nhóm công thức và nguồn slide nằm trong docs/formulas.csv; bảng kiểm có {len(ITEMS)} mục bằng chứng."
    front[-2]["paragraphs"]=[spec["figure"][1] for spec in body if spec.get("figure")]
    front[-1]["paragraphs"]=[spec["table"]["title"] for spec in body if spec.get("table")]
    for spec in appendices:
        if spec["title"].startswith("Phụ lục D.1"):
            spec["paragraphs"][-1]=f"Bảng kiểm {len(ITEMS)} mục và {len(FORMULAS)} nhóm công thức: docs/DANH_MUC_BAO_CAO_N06.xlsx. Sheet Ra_soat_lai_slide ghi từng nội dung thêm và lý do không áp dụng một số bài tập riêng."
    return front+body+bibliography+appendices, {"front_pages_planned":len(front),"body_pages_planned":len(body),"references_pages_planned":len(bibliography),"appendix_pages_planned":len(appendices)}


def build_review_guide(inventory, formulas, lectures, destination):
    pages = [page("BẢNG, HÌNH, CÔNG THỨC CẦN CÓ TRONG BÁO CÁO", ["Nhóm 06 — SEED 2032. Đối chiếu đề PDF và 7 tệp slide, tổng cộng 430 trang.", "Bảng kiểm bao gồm ghi chú nêu trực tiếp trong slide và nội dung cần để giải thích kết quả dù slide không ghi phải đưa vào báo cáo.", "Số liệu minh họa của bài giảng không phải kết quả nhóm. Áp dụng phương pháp trên ULB; ưu tiên cách chia theo thời gian, AP và hàm chi phí đúng Đề 1.", "Bắt buộc giữ các lần thử kém và phân tích lỗi thật. Với lỗi được cố ý tạo (thiếu phi prime ở BP2), ghi rõ là thí nghiệm kiểm tra.", "Nguồn chi tiết và tệp dữ liệu: mở DANH_MUC_BAO_CAO_N06.xlsx trong thư mục docs."])]
    for start in range(0,len(inventory),5):
        part = inventory.iloc[start:start+5]
        texts=[]
        for _, row in part.iterrows():
            texts.extend([f"{row.ma_yeu_cau} — {row.noi_dung} [{row.muc_do}]", f"Đặt tại {row.vi_tri_bao_cao}; nguồn {row.slide_nguon}. Tệp: {row.tep_bang_hinh}", str(row.ghi_chu)])
        pages.append(page(f"Danh mục bằng chứng {start+1}–{min(start+5,len(inventory))}",texts))
    for start in range(0,len(formulas),4):
        texts=[]
        for _, row in formulas.iloc[start:start+4].iterrows():
            texts.extend([f"{row.so_cong_thuc} {row.noi_dung}",str(row.cong_thuc_va_quy_uoc),f"Nguồn: {row.nguon}; mã: {row.ham_ma_nguon}"])
        pages.append(page("Công thức và quy ước — đối chiếu mã",texts))
    pages.append(page("Ba điểm dễ áp dụng nhầm từ slide", ["1. MLP: slide lưu W theo hàng nơron, mã lưu chuyển vị. Phải trình bày rõ khi viết BP1–BP4 và tính tay.", "2. Ví dụ slide có CustomerID và RFM, bộ ULB này không có. Không tự tạo đặc trưng khách hàng hoặc gán đơn vị triệu đồng/USD.", "3. Ví dụ chi phí tín dụng 10FN+FP và một số ví dụ chia ngẫu nhiên không thay cho yêu cầu Đề 1: Amount_FN+c×mọi cảnh báo, chia 60/20/20 theo thời gian.", "Chương 4 hiện thiếu mục 4.4–4.5 giảm chiều; vẫn làm PCA/LDA theo PDF, bổ sung trích dẫn thật từ tài liệu đề cương."]))
    return write_docx(pages,destination)


def progress_pages(result, cfg):
    audit=read_json(result,"data_audit",{})
    metrics=Path(result)/"tables"/"Bang_6_4_validation_models.csv"
    initial_table=None
    if metrics.exists():
        initial=pd.read_csv(metrics)
        initial=initial[initial.model.isin(["Logistic_original","PLA","Pocket"])][["model","AP","ROC_AUC"]]
        initial_table={"title":"Bảng 2. Kết quả validation ban đầu, không dùng test","columns":["Mô hình","AP","ROC-AUC"],"rows":initial.values.tolist()}
    return [
        page("BÁO CÁO TIẾN ĐỘ — NHÓM 06",["Học phần Học máy nâng cao — Đề 1: Phát hiện gian lận thẻ tín dụng. Mốc nộp theo đề: 30/11/2026.",f"SEED={cfg.seed}. Dữ liệu gốc {audit.get('raw_rows','?')} dòng, {audit.get('raw_fraud','?')} gian lận; loại {audit.get('duplicates_removed','?')} dòng trùng.","Đã thực hiện đọc/kiểm tra dữ liệu, EDA và chia theo thời gian. Không dùng test để chọn mô hình."],table=table_block(result,"Bang_1_1_split_counts",{"split":"Tập","n":"Số mẫu","fraud":"Gian lận","fraud_rate":"Tỷ lệ"},3,"Bảng 1. Kích thước các tập")),
        page("2. EDA và kết quả mô hình ban đầu",["AP được dùng thay accuracy vì nhãn mất cân bằng mạnh. Các hình Amount, thời gian và tương quan nằm trong results/N06/figures."],table=initial_table,figure=evidence_figure(result,"Hinh_4_1_optimizers","Hình 1. So sánh loss các bộ tối ưu trên cùng mẫu con train.")),
        page("3. Công việc, vấn đề và kế hoạch tiếp theo",["Dữ liệu: đã kiểm tra dòng trùng, thứ tự Time, tỷ lệ nhãn từng tập; mọi scaler/PCA/LDA/chọn biến fit train.","Đã gặp và xử lý: gradient check tại điểm gãy ReLU; LP toàn tập vượt bộ nhớ. Giải pháp và kiểm thử được ghi trong nhật ký kỹ thuật.","Hoàn thiện: các bảng R1–R4; CI bootstrap; phân tích ít nhất 10 FP/FN; nhóm tự viết nhận xét và hoàn thành tính tay, khai báo AI.","Hạn cuối hồ sơ: 25/12/2026; bảo vệ ghi trong đề: 30/12/2026. Nhóm điền tên, mã sinh viên và kết quả đã tự kiểm tra trước khi nộp."])
    ]


def export_pdfs(root, directory):
    if sys.platform != "win32":
        return {"status":"needs_office_export","reason":"Open DOCX in Word/LibreOffice and export PDF"}
    command=["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",str(Path(root)/"scripts"/"export_documents.ps1"),"-InputDirectory",str(Path(directory).resolve())]
    process=subprocess.run(command,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=240,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    return {"returncode":process.returncode,"stdout":process.stdout,"stderr":process.stderr}
