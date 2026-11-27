from __future__ import annotations

from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from src.common import save_json, sha256


LECTURES = {
    "GD-LT": ("học máy nâng cao tiết 1-5 ver 2.0.pdf", "Chương 1 — lý thuyết"),
    "GD-TH": ("Chuong1_GradientDescent tiết 6-9.pdf", "Chương 1 — thực hành"),
    "PLA-1": ("Chuong2_Perceptron_2.1-2.3_60slides [Autosaved].pdf", "Chương 2 — mục 2.1–2.3"),
    "PLA-2": ("Chuong2_Perceptron_2.4-2.6_60slides.pdf", "Chương 2 — mục 2.4–2.6"),
    "MLP-1": ("Chuong3_MLP_3.1-3.2_60slides (1).pdf", "Chương 3 — mục 3.1–3.2"),
    "MLP-2": ("Chuong3_MLP_3.3-3.4_70slides.pdf", "Chương 3 — mục 3.3–3.4"),
    "FT": ("Chuong4_DacTrung_4.1-4.3_70slides.pdf", "Chương 4 — mục 4.1–4.3"),
}

# Keep the report within the supplied lessons and the assignment's explicit
# requirements. A missing lecture is never presented as an already taught topic.
SCOPE = [
    ("Chương 1", "Logistic; GD, SGD, mini-batch, momentum; z-score; kiểm tra gradient", "Slide GD-LT/GD-TH; đề B2–B3", "Nội dung slide, áp dụng cho Đề 1"),
    ("Chương 2", "PLA, Pocket, nhãn ±1, lỗi theo epoch, ảnh hưởng seed và eta", "Slide PLA-1/PLA-2; đề B4", "Nội dung slide, áp dụng cho Đề 1"),
    ("Chương 3", "MLP; sigmoid/ReLU; BP1–BP4; Xavier/He; L2; dừng sớm", "Slide MLP-1/MLP-2; đề B5", "Nội dung slide, áp dụng cho Đề 1"),
    ("Chương 4", "Fisher, tương quan, log1p, chu kỳ sin/cos, đặc trưng thời gian", "Slide FT 4.1–4.3; đề B6", "Nội dung slide, áp dụng cho Đề 1"),
    ("Kiểm chứng", "Lỗi BP2 có kiểm soát, gradient biến mất, cấu hình chưa đạt", "MLP-2 tr. 40; GD-TH tr. 45–47", "Bài thực hành trong slide"),
    ("B4.2", "Kiểm tra khả tách bằng scipy.optimize.linprog", "Đề tr. 6, B4.2", "Yêu cầu đề; chỉ giải thích ràng buộc và trạng thái nghiệm"),
    ("B6", "Mahalanobis; PCA; Fisher LDA; chọn biến bằng L1", "Đề tr. 7–8, 11", "Theo đề; bộ slide FT được cung cấp chưa có 4.4–4.5"),
    ("R1–R3", "AP/ROC; ngưỡng theo chi phí; lấy mẫu ngẫu nhiên; hiệu chỉnh; Brier", "Đề tr. 11–12; bài [4]", "Theo yêu cầu riêng Đề 1"),
    ("R4/B9", "PCA T²/SPE; thiếu nhãn; bootstrap CI và ΔAP", "Đề tr. 9, 12", "Theo yêu cầu riêng và đánh giá của đề"),
]

# A lecture example is mapped to its relevant method, not treated as a command
# to replace the assignment's dataset, splitting protocol, units or metrics.
ITEMS = [
    ("B1.1", "Bắt buộc", "Bài toán, người dùng, chi phí FP/FN, lý do dùng AP", "Chương 1", "MLP-2:44,48,68", "data_audit.json", "Không lấy accuracy làm chỉ số chọn mô hình."),
    ("B1.2", "Bắt buộc", "Nguồn, giấy phép, SHA-256 và từ điển mọi biến", "Chương 1", "FT:9", "tables/Bang_1_2_data_dictionary.csv", "Amount dùng đơn vị tiền của dữ liệu; không tự gọi là USD hay triệu đồng."),
    ("B1.3", "Bắt buộc", "Thống kê mô tả train", "Chương 1", "FT:11", "tables/Bang_1_3_train_descriptive.csv", "Nhận xét định lượng, không chỉ dán bảng."),
    ("B1.3", "Bắt buộc", "Hình phân bố nhãn", "Chương 1", "MLP-2:44,68", "figures/Hinh_1_1_labels.png", "Ghi tỷ lệ gian lận và baseline luôn đoán hợp lệ."),
    ("B1.3", "Bắt buộc", "Hình phân bố Amount theo lớp", "Chương 1", "FT:39-40", "figures/Hinh_1_2_amount.png", "Phân tích đuôi phân bố; không xóa máy móc giao dịch lớn."),
    ("B1.3", "Bắt buộc", "Hình mật độ giao dịch theo thời gian", "Chương 1", "FT:31,47-48", "figures/Hinh_1_3_time_density.png", "Time là thời gian tương đối; mốc nửa đêm chỉ là giả định."),
    ("B1.3 B6.1", "Bắt buộc", "Ma trận tương quan đặc trưng", "Chương 1/3", "FT:15,18", "figures/Hinh_1_4_correlation.png", "Nêu các nhóm dư thừa; kiểm chứng V1–V28 trên train."),
    ("B1.4", "Bắt buộc", "Bảng chia tập 60/20/20 theo thời gian", "Chương 1", "FT:30-31; MLP-2:34", "tables/Bang_1_1_split_counts.csv", "Quy định đề ưu tiên hơn các ví dụ chia ngẫu nhiên trên slide."),
    ("B2", "Bắt buộc", "Công thức, ký hiệu và suy dẫn weighted BCE", "Chương 2", "GD-TH:40-43; MLP-2:10-17", "formulas.csv", "Mỗi mục trích tài liệu thật; có bảng đổi quy ước ma trận."),
    ("B3.1 B3.2", "Bắt buộc", "Loss GD/SGD/mini-batch/momentum theo số cập nhật", "Chương 4", "GD-TH:28-35", "figures/Hinh_4_1_optimizers.png", "Cùng khởi tạo/eta; kèm bảng số cập nhật tới cùng mức loss."),
    ("B3.3", "Bắt buộc", "Bốn eta, có/không z-score, gồm lần thử chưa đạt", "Chương 4", "GD-TH:12-15,22,45-47", "figures/Hinh_4_2_learning_rates.png", "Mô tả dao động/phân kỳ khi quan sát được; không gán nhãn lỗi giả."),
    ("B3.3", "Cần để giải thích", "Độ cong và số điều kiện Hessian tại khởi tạo", "Chương 4", "GD-LT:25,32-34", "tables/Bang_4_6_curvature.csv", "Giới hạn eta từ xấp xỉ bậc hai là cục bộ."),
    ("B3.4", "Bắt buộc", "Kiểm tra gradient logistic và đối chứng thư viện", "Chương 4", "GD-LT:30; GD-TH:16-19", "logistic_gradient_check.json", "Sai số gradient ≤1e-6; kiểm tra đổi hệ số L2 trước khi so sánh."),
    ("B4.2", "Bắt buộc", "LP và kết luận khả tách tuyến tính", "Chương 4", "PLA-1:14-16; PLA-2:17-22", "linear_separability.json", "Hết thời gian không chứng minh không khả tách."),
    ("B4.3", "Bắt buộc", "Số lỗi PLA/Pocket theo epoch", "Chương 4", "PLA-2:21-25,28", "figures/Hinh_4_3_pla_pocket.png", "Pocket kiểm tra sau mỗi cập nhật như slide 25; không chỉ trả epoch cuối."),
    ("B4.3", "Bắt buộc", "Năm seed, trung bình ± độ lệch chuẩn, ảnh hưởng chuẩn hóa", "Chương 4", "PLA-2:20,28", "tables/Bang_4_4_pla_mean_std.csv", "Ghi seed dẫn xuất từ SEED=2032."),
    ("B4.3", "Bắt buộc", "Thử tính bất biến eta khi w0=0", "Chương 4", "PLA-2:11", "pla_eta_invariance.json", "Nêu ảnh hưởng làm tròn nếu xuất hiện sai khác số học."),
    ("B4.4", "Bắt buộc", "Vùng quyết định Pocket và MLP trên hai biến", "Chương 4", "PLA-2:46-51; MLP-1:36", "figures/Hinh_4_4_decision_regions.png", "Đây là mô hình minh họa huấn luyện riêng trên hai biến."),
    ("B5.1", "Cần để giải thích", "Sơ đồ kiến trúc MLP, kích thước W/b và số tham số", "Chương 5", "MLP-1:27-29,41", "figures/Hinh_5_5_network_architecture.png", "Trong mã W_code = W_slide chuyển vị; các gradient đổi theo cùng quy ước."),
    ("B2 B5.3", "Cần để giải thích", "Đồ thị hàm kích hoạt và đạo hàm", "Chương 2/5", "MLP-1:11-14", "figures/Hinh_2_1_activation_derivatives.png", "Liên hệ bão hòa sigmoid và điểm gãy ReLU."),
    ("B5.2", "Bắt buộc", "Sai số từng W/b trên hai kiến trúc", "Chương 5", "MLP-2:23", "tables/Bang_5_2_gradient_checks.csv", "Ít nhất một kiến trúc có hai tầng ẩn; float64, ≤1e-6."),
    ("B5.2", "Ghi chú slide cần đưa", "Cố ý bỏ phi prime ở BP2, kiểm tra và sửa", "Chương 5", "MLP-2:40(a)", "figures/Hinh_5_3_BP2_before_after.png", "Gắn nhãn lỗi được chủ động tạo trong thí nghiệm, không giả là lịch sử làm bài."),
    ("B5.3", "Ghi chú slide cần đưa", "So sánh gradient qua mạng sâu: sigmoid/Xavier và ReLU/He", "Chương 5", "MLP-2:25,40(d)", "figures/Hinh_5_4_vanishing_gradient.png", "Cùng dữ liệu nhỏ và seed; không lấy số minh họa trên slide làm kết quả nhóm."),
    ("B5.3 B5.4", "Bắt buộc", "Bảng kiến trúc, khởi tạo 0/hằng số, optimizer, L2, dừng sớm", "Chương 5", "MLP-1:40,43-47; MLP-2:28,34-35", "tables/Bang_5_1_mlp_ablation.csv", "Giữ cả cấu hình kém; kết luận dựa trên AP quan sát được."),
    ("B5.4", "Bắt buộc", "Learning curve train/validation và chẩn đoán quá khớp", "Chương 5", "MLP-2:33-37", "figures/Hinh_5_2_learning_curves.png", "Không dùng test để dừng sớm; chênh lệch loss là dấu hiệu cần phân tích."),
    ("B5.5", "Bắt buộc", "Đối chứng MLP thư viện và giải thích chênh lệch", "Chương 5", "MLP-2:43,47", "tables/Bang_5_3_library_comparison.csv", "Khai báo khác biệt khởi tạo, chuẩn hóa gradient và điều kiện dừng."),
    ("B6.1", "Bắt buộc", "Bảng/hình xếp hạng Fisher", "Chương 3", "FT:12-13,18", "figures/Hinh_3_2_fisher_ranking.png", "Phương sai Fisher chia n như ghi chú slide 18; PCA hiệp phương sai chia n−1 theo đề."),
    ("B6.2", "Bắt buộc", "Sáu đặc trưng: công thức, ý nghĩa, Fisher", "Chương 3", "FT:39-40,47-49", "tables/Bang_3_3_new_features.csv", "Không có CustomerID nên không làm RFM riêng từng khách; dùng mật độ toàn hệ thống có tính nhân quả."),
    ("B6.2", "Cần để giải thích", "Amount trước/sau log1p và độ lệch phân bố", "Chương 3", "FT:39-40", "figures/Hinh_3_3_amount_before_after.png", "Dùng dữ liệu thật; giữ cả giá trị 0."),
    ("B6.3", "Bắt buộc", "PCA: phương sai giải thích, tích lũy, loadings và tái tạo", "Chương 3", "FT:4 (4.4–4.5 chưa có trong bộ slide)", "figures/Hinh_3_1_pca_variance.png", "Bổ sung theo đề và tài liệu [1]–[3]; trị riêng khớp thư viện ≤1e-6."),
    ("B6.4", "Bắt buộc", "LDA, hai họ chọn đặc trưng và danh sách giữ lại", "Chương 3", "FT:4,16", "tables/Bang_3_6_selected_features.csv", "LDA hai lớp một chiều; tuyệt đối không chọn trên test."),
    ("B6.5", "Bắt buộc", "Bảng AP + CI cho gốc/mới/PCA/chọn biến/LDA", "Chương 3", "FT:16,28-29,66(c)", "tables/Bang_3_8_feature_AP_confidence.csv", "Cả logistic và MLP, cùng cách chia; nêu thêm chiều chưa chắc tốt hơn."),
    ("R1 B9.1", "Bắt buộc", "PR/ROC mọi mô hình, AP, ROC-AUC và Precision/Recall theo ngân sách", "Chương 6", "MLP-2:44,68", "figures/Hinh_6_4_PR_ROC.png", "Ngân sách đúng 0,1%;0,5%;1% theo đề."),
    ("R2", "Bắt buộc", "Chi phí theo ngưỡng và bảng ba chính sách ngưỡng", "Chương 6", "MLP-2:48", "tables/Bang_6_7_test_cost_policies.csv", "Không dùng công thức 10FN+FP của ví dụ tín dụng; dùng Amount_FN+c×mọi cảnh báo của đề."),
    ("R3", "Bắt buộc", "Ba cách mất cân bằng, reliability diagram và Brier trước/sau", "Chương 6", "Bài [4] trong đề", "figures/Hinh_6_6_test_reliability.png", "Beta là tỷ lệ giữ lớp hợp lệ; validation/test giữ phân bố gốc."),
    ("R4", "Bắt buộc", "PCA normal-only, T2/SPE, AP và Recall@1%", "Chương 6", "Yêu cầu riêng trong PDF trang 12", "tables/Bang_6_2_R4_pca_validation.csv", "Khớp PCA bằng normal train; k và ngưỡng chọn trên validation."),
    ("R4", "Bắt buộc", "Đường AP theo 10/25/50/100% nhãn gian lận, ≥5 seed", "Chương 6", "Yêu cầu riêng trong PDF trang 12", "figures/Hinh_6_5_labels_test.png", "Không đổi nhãn gian lận chưa chọn thành hợp lệ."),
    ("B9.1 RQ2", "Bắt buộc", "CI 95% và bootstrap ghép cặp chênh lệch AP", "Chương 6/Kết luận", "PDF trang 9,12", "paired_bootstrap_AP_difference.json", "Ít nhất 1000 lần; không suy ý nghĩa thống kê chỉ từ việc hai CI chồng nhau."),
    ("B9.2", "Bắt buộc", "Ma trận nhầm lẫn và ít nhất 10 lỗi FP/FN thực tế", "Chương 6/Phụ lục D", "MLP-2:61,63,68", "tables/Bang_6_10_error_audit.csv", "Phân nhóm nguyên nhân; không suy nhân quả từ các biến đã ẩn danh."),
    ("B7", "Bắt buộc", "Tính tay logistic+PLA, MLP 2–2–1, PCA+LDA", "Phụ lục A", "PLA-2:12-14; MLP-2:18-20; đề trang 8-9", "Phu_luc_A_computed_reference.json", "Đây là tham chiếu tính bằng mã; nhóm phải tự tính tay, trình bày 4 số lẻ, kiểm tra ≤1e-4."),
    ("B10", "Bắt buộc", "Nhật ký lỗi thật và bảng trước–sau của thí nghiệm không đạt", "Chương 4/5/Phụ lục D", "GD-TH:45-47; MLP-2:40", "development_issue_log.json", "Phân biệt lỗi phát triển thật, cấu hình không tốt và lỗi cố ý tạo."),
    ("B10", "Bắt buộc", "Bảng truy vết hình/bảng tới mã và dữ liệu", "Phụ lục D", "PDF Phụ lục 2", "tables/Phu_luc_D_truy_vet.csv", "Một lệnh chạy lại ≤60 phút; kèm phiên bản và SHA-256."),
    ("B2 B4.1", "Bổ sung sau rà soát", "Đổi quy ước nhãn và vị trí bias giữa slide/mã", "Chương 2", "PLA-1:18,20-21", "slide_review_notes.json", "Đề dùng +1=gian lận; mã đặt bias cuối vector. Đổi đồng thời x và w."),
    ("B2 B4.1", "Bổ sung sau rà soát", "Phân biệt J_P=0 và mọi mẫu bị tính sai tại w=b=0", "Chương 2", "PLA-1:40-46", "tables/Bang_4_10_perceptron_zero_boundary.csv", "Điều kiện dừng là mọi yg>0 hoặc hết ngân sách, không chỉ loss bằng 0."),
    ("B3.1 B3.2", "Bổ sung sau rà soát", "Bảng epoch, cập nhật, thời gian, loss và độ gồ ghề", "Chương 4", "GD-TH:28-30,54", "tables/Bang_4_8_speed_noise.csv", "Std chênh lệch loss theo epoch là chỉ báo quan sát, không gọi là phương sai gradient."),
    ("B3.2 B3.3", "Bổ sung sau rà soát", "Quỹ đạo trên đường đồng mức và ảnh hưởng gamma", "Chương 4", "GD-LT:50; GD-TH:32-34", "figures/Hinh_4_5_momentum_contours.png", "Gắn nhãn minh họa toán học f=0,1x²+2y²; không gọi là mô hình ULB."),
    ("B4.2 B4.3", "Bổ sung sau rà soát", "Cận Novikoff có điều kiện; kiểm tra ba eta dương", "Chương 4/Phụ lục E.2", "PLA-2:18-20,28", "tables/Bang_4_11_pla_three_eta.csv", "Không dùng cận của tập khả tách cho toàn train đã được LP kết luận không khả tách."),
    ("B6.1 B6.2", "Bổ sung sau rà soát", "Sáu tiêu chí đặc trưng tốt áp dụng vào ULB", "Phụ lục E.3", "FT:11,15-18", "tables/Bang_3_10_feature_quality.csv", "Phân biệt, bất biến, ổn định, không dư thừa, sẵn lúc dự đoán, chi phí/giải thích."),
    ("B6.2", "Bổ sung sau rà soát", "Đủ tên, công thức, ý nghĩa tiếng Việt và Fisher của sáu biến", "Chương 3/Phụ lục E.3", "FT:11,39-40,47-49,66", "tables/Bang_3_11_new_features_report.csv", "Không dùng hành vi theo khách khi ULB không có CustomerID."),
]


FORMULAS = [
    ("(2.1)", "Sigmoid", "z_i = x_i^T w + b; p_i = 1/(1+exp(−z_i))", "GD-TH:40-43; MLP-2:10", "src.optim_linear.logistic_loss_grad"),
    ("(2.2)", "Weighted BCE + L2", "J = −(1/n) Σ a_i[y_i ln p_i +(1−y_i)ln(1−p_i)] +(λ/2)||w||²; a_i=n/(2n_{y_i})", "Đề B3; MLP-2:35", "src.optim_linear.logistic_loss_grad"),
    ("(2.3)", "Suy dẫn gradient BCE", "∂ell/∂p = −a[y/p−(1−y)/(1−p)]; ∂p/∂z=p(1−p); ∂ell/∂z=a(p−y)", "MLP-2:10-11; mở rộng trọng số theo đề", "src.optim_linear.logistic_loss_grad"),
    ("(2.4)", "Gradient logistic", "∇w J = X^T[a⊙(p−y)]/n + λw; ∂J/∂b = Σa_i(p_i−y_i)/n", "GD-TH:41; đề B3", "src.optim_linear.logistic_loss_grad"),
    ("(2.5)", "GD/SGD/mini-batch", "θ ← θ−ηg; g là gradient toàn train / một mẫu / trung bình mini-batch", "GD-LT:23,40-41; GD-TH:29", "src.optim_linear.LogisticGD.fit"),
    ("(2.6)", "Momentum và đổi quy ước", "Mã: v←μv+g; θ←θ−ηv. Slide: u←μu+ηg; θ←θ−u. Tương đương khi η cố định và u=ηv.", "GD-LT:33; GD-TH:33", "src.optim_linear.LogisticGD.fit; src.mlp.MLP.fit"),
    ("(2.7)", "PLA và mất mát", "g=x_tilde^T w_tilde; sai khi yg≤0; w_tilde←w_tilde+ηy x_tilde; J_P=Σ_{yg≤0}(−yg)", "PLA-1:42-47; PLA-2:8", "src.perceptron.Perceptron.fit"),
    ("(2.8)", "Sigmoid/ReLU/tanh và đạo hàm", "σ′=σ(1−σ); ReLU′=1[z>0] ở z≠0; tanh′=1−tanh²(z)", "MLP-1:11-14", "src.mlp.MLP._activate; MLP._derivative"),
    ("(2.9)", "Forward và quy ước W", "Slide: Z=A W_slide^T+b; mã: Z=A W_code+b; W_code=W_slide^T", "MLP-1:27,29", "src.mlp.MLP.forward"),
    ("(2.10)", "BP1 có trọng số", "Δ^(L) = a⊙(P−Y)/m; a broadcast theo hàng; m là số mẫu mini-batch", "MLP-2:13,17; đề B5", "src.mlp.MLP.loss_grad"),
    ("(2.11)", "BP2 theo quy ước mã", "Δ^(l−1)=(Δ^(l) W_code^(l)^T)⊙φ′(Z^(l−1))", "MLP-2:13-17", "src.mlp.MLP.loss_grad"),
    ("(2.12)", "BP3/BP4 và L2", "∇W_code^(l)J=A^(l−1)^T Δ^(l)+λW_code^(l); ∇b^(l)J=Σ_hàng Δ^(l)", "MLP-2:15,17,35", "src.mlp.MLP.loss_grad"),
    ("(2.13)", "Sai phân hữu hạn", "g_num,k=[J(θ+εe_k)−J(θ−εe_k)]/(2ε); ε=10⁻⁵; err=||g_num−g||/(||g_num||+||g||)≤10⁻⁶", "GD-LT:30; MLP-2:23; đề B3.4/B5.2", "src.optim_linear.gradient_check; src.mlp.MLP.gradient_check"),
    ("(3.1)", "Z-score", "z_j=(x_j−μ_train,j)/σ_train,j; σ chia n; cột hằng có scale=1", "FT:18,30,39", "src.features.ZScore"),
    ("(3.2)", "Fisher", "F_j=(μ_1j−μ_0j)²/(σ_1j²+σ_0j²); phương sai trong lớp chia n", "FT:12,18", "src.features.fisher_scores"),
    ("(3.3)", "Đặc trưng thời gian/log", "logAmount=ln(1+Amount); sinDay=sin(2π(Time mod 86400)/86400); cosDay=cos(...)", "FT:40,47", "src.features.FeatureBuilder"),
    ("(3.4)", "Khoảng cách và mật độ", "d_M=√[(V−μ_0)^T(Σ_0+εI)^−1(V−μ_0)]; density(t)=#{t−300<t_j<t}/300", "Đề trang 11; FT:48-49", "src.features.FeatureBuilder; causal_density"),
    ("(3.5)", "PCA", "C=(X−mean)^T(X−mean)/(n−1); Cv_j=λ_jv_j; Z=(X−mean)V_k; EVR_j=λ_j/Σλ", "Đề B6.3/B7.3; FT:4 chỉ dẫn đọc", "src.features.PCA"),
    ("(3.6)", "Fisher LDA", "S_W=Σ_cΣ_{i∈c}(x_i−m_c)(x_i−m_c)^T; S_B=Σ_cn_c(m_c−m)(m_c−m)^T; S_Bv=λS_Wv", "Đề B6.4; tài liệu [1],[2]", "src.features.FisherLDA"),
    ("(3.7)", "LDA hai lớp", "w∝(S_W+εI)^−1(m_1−m_0); chuẩn hóa ||w||=1; z=x^T w", "Đề B2.2/B7.3", "src.features.FisherLDA; src.hand_calc.hand_reference"),
    ("(6.1)", "Chỉ số", "Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN); AP=Σ_k(R_k−R_{k−1})P_k", "MLP-2:44,61; đề R1", "src.evaluate.ranking_metrics"),
    ("(6.2)", "Chi phí Đề 1", "Cost(τ)=Σ_{i:y_i=1,score_i<τ}Amount_i+c·#{score_i≥τ}; c∈{2,5,10}", "Đề R2; MLP-2:48 chỉ là ví dụ ý tưởng", "src.evaluate.cost_curve; threshold_metrics"),
    ("(6.3)", "Hiệu chỉnh lấy mẫu dưới", "p=βp_s/(βp_s−p_s+1); β=n_normal_retained/n_normal_original", "Đề R3; bài [4]", "src.evaluate.correct_undersampling"),
    ("(6.4)", "Brier", "BS=(1/n)Σ_i(p_i−y_i)²; càng nhỏ càng tốt; đọc cùng reliability diagram", "Đề R3", "src.experiments.imbalance_experiment; final_evaluation"),
    ("(6.5)", "PCA bất thường", "T²=Σ_{j=1}^k z_j²/λ_j; SPE=||x−x_hat||²; PCA/scaler chỉ fit normal train", "Đề R4", "src.features.PCA.anomaly_scores"),
    ("(6.6)", "Bootstrap ghép cặp", "ΔAP_b=AP_MLP(I_b)−AP_LR(I_b); CI95%=[quantile_0.025,quantile_0.975] của 1000 mẫu lặp", "Đề B9.1/RQ2", "src.evaluate.bootstrap_ap"),
    ("(4.1)", "Số lỗi và loss perceptron", "J_01=Σ1[yg≤0]; J_P=Σmax(0,−yg); tại w=b=0: J_01=n nhưng J_P=0", "PLA-1:40-46", "reporting.slide_review.add_evidence"),
    ("(4.2)", "Cận hội tụ có điều kiện", "Nếu tồn tại ||w*||=1 với γ=min_i y_i w*^T x_tilde_i>0 và R=max_i||x_tilde_i||, số cập nhật K≤(R/γ)²", "PLA-2:18-20", "src.perceptron.Perceptron.fit (giả thiết giải thích trong báo cáo)"),
    ("(5.1)", "Phương sai khởi tạo", "Xavier: W~N(0,2/(fan_in+fan_out)); He: W~N(0,2/fan_in); bias=0", "MLP-1:43-47", "src.mlp.MLP.initialize"),
    ("(5.2)", "Số tham số MLP", "P=Σ_l(d_(l−1)+1)d_l; tổng trọng số và bias trên các tầng", "MLP-1:41,58", "reporting.diagnostics.additional_result_figures"),
]


def build_catalog(root, result, destination):
    root, result, destination = Path(root), Path(result), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, importance, content, chapter, source, evidence, note in ITEMS:
        location = destination/evidence if evidence == "formulas.csv" else result/evidence
        rows.append(dict(ma_yeu_cau=code, muc_do=importance, noi_dung=content, vi_tri_bao_cao=chapter,
                         slide_nguon=source, tep_bang_hinh=evidence, trang_thai="Đã sinh tệp — nhóm cần viết nhận xét" if location.exists() else "Chờ kết quả/chưa sinh", ghi_chu=note))
    formulas = pd.DataFrame(FORMULAS, columns=["so_cong_thuc", "noi_dung", "cong_thuc_va_quy_uoc", "nguon", "ham_ma_nguon"])
    formulas.to_csv(destination/"formulas.csv", index=False, encoding="utf-8-sig")
    # Re-evaluate formula row after writing it.
    for row in rows:
        if row["tep_bang_hinh"] == "formulas.csv":
            row["trang_thai"] = "Đã sinh tệp — nhóm cần tự suy dẫn và đọc tài liệu"
    inventory = pd.DataFrame(rows)
    inventory.to_csv(destination/"danh_muc_bao_cao.csv", index=False, encoding="utf-8-sig")
    lectures = []
    for alias, (filename, description) in LECTURES.items():
        path = root/"Slide"/filename
        lectures.append(dict(ky_hieu=alias, ten_tai_lieu=description, tep=filename,
                             so_trang=len(PdfReader(path).pages) if path.exists() else None,
                             sha256=sha256(path) if path.exists() else "Không có tệp"))
    lecture_frame = pd.DataFrame(lectures)
    lecture_frame.to_csv(destination/"doi_chieu_slide.csv", index=False, encoding="utf-8-sig")
    scope_frame = pd.DataFrame(SCOPE, columns=["pham_vi", "noi_dung", "nguon", "cach_trinh_bay"])
    scope_frame.to_csv(destination/"pham_vi_noi_dung.csv", index=False, encoding="utf-8-sig")
    from reporting.slide_review import audit_sources
    reviewed=audit_sources(root,result,destination)
    with pd.ExcelWriter(destination/"DANH_MUC_BAO_CAO_N06.xlsx", engine="xlsxwriter") as writer:
        for name, frame in [("Bang_hinh_can_co", inventory), ("Cong_thuc", formulas), ("Nguon_slide", lecture_frame), ("Pham_vi_noi_dung", scope_frame), ("Ra_soat_lai_slide",reviewed)]:
            frame.to_excel(writer, sheet_name=name, index=False)
            worksheet = writer.sheets[name]
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, len(frame), len(frame.columns)-1)
            header = writer.book.add_format({"bold": True, "bg_color": "#17365D", "font_color": "white", "text_wrap": True, "valign": "top"})
            wrap = writer.book.add_format({"text_wrap": True, "valign": "top"})
            for i, column in enumerate(frame.columns):
                worksheet.write(0, i, column, header)
                worksheet.set_column(i, i, 20 if i < 2 else 48, wrap)
            worksheet.set_default_row(65)
            worksheet.set_row(0, 32)
    return inventory, formulas, lecture_frame
