# HMNC — Nhóm 06 — Phát hiện gian lận thẻ tín dụng

Đúng **Đề 1**, mục 4.2 của `BCCD_HMNC_004295_DeBai_5De.pdf` (không phải đề trộm điện). Mã nhóm đã xác nhận: **G=06, SEED=2032**.

Đây là dự án NumPy, quy trình thực nghiệm và **khung bằng chứng để nhóm tự hoàn thiện báo cáo**. Mã được AI hỗ trợ; khai báo phạm vi thực tế trong Phụ lục C, tự hiểu phần lõi và tuân thủ mục 7 trước khi nộp. Không gọi kết quả máy là tính tay, không tạo chữ ký/đóng góp giả.

## Chạy lại

**Notebook duy nhất: `HMNC_N06_Matplotlib.ipynb`**, có tiêu đề đầu tệp **“NHÓM 06 — BẢN VẼ BẰNG MATPLOTLIB”**. Tệp chứa đủ 12 tệp `src/*.py`, 27 hình và toàn bộ 51 bảng kết quả. Các hàm/lớp được định nghĩa trong ô Python thông thường, bỏ import nội bộ vì mã đã cùng nằm trong notebook. Mỗi biểu đồ có mã `plt.plot`, `bar`, `hist`, `imshow` hoặc `contourf` ngay tại vị trí trình bày; chạy ô sẽ vẽ lại bằng Matplotlib từ số liệu. Không đọc ảnh PNG, không dùng ZIP/Base64 hoặc bộ nạp module riêng để hiển thị kết quả. Run All mặc định không cần thư mục `src/` hoặc `results/`; số liệu CSV/JSON được lưu kèm dạng văn bản thông thường. Các notebook cũ và bản sao dự phòng đã được xóa theo yêu cầu; script chỉ sinh notebook này.

Phần **B — Kết quả, bảng, hình và công thức** có bảng hướng dẫn đọc theo B1–B10/R1–R4. Có thể sửa trực tiếp màu, nhãn, tiêu đề và kích thước của từng hình rồi chạy lại ô. Chọn kernel tại thư mục chứa chính notebook để Run All; chỉ cần tệp `.ipynb` này và các thư viện đã cài. Mặc định vẽ lại từ số liệu đo được; ô huấn luyện đầy đủ nằm ở phần D, cần dữ liệu ULB gốc và ghi kết quả mới vào thư mục có thời gian riêng.

Phạm vi theo yêu cầu: bốn chương trong `Slide/` và các mục bắt buộc của PDF. Sheet `Pham_vi_noi_dung` trong Excel ghi rõ nguồn của từng phần. PCA/LDA và các yêu cầu riêng của đề không được trình bày như nội dung đã có trong bộ slide FT 4.1–4.3.

Mở **`HMNC_N06_Matplotlib.ipynb`** trong VS Code để xem bảng, biểu đồ, công thức và các lần thử chưa đạt theo từng chương. Chọn kernel Python 3.12 rồi Run All; mặc định vẽ lại từ số liệu đã lưu. Cài thêm bằng `python -m pip install -r requirements-notebook.txt`. Chỉ bật `RUN_TRAINING=True` ở phần D khi cần chạy lại toàn bộ.

Môi trường tham chiếu: Windows, Python 3.12.10, CPU i5-11400H, khoảng 16 GB RAM; NumPy 2.3.5, pandas 3.0.1, SciPy 1.17.1, scikit-learn 1.8.0, Matplotlib 3.10.8. Phiên bản thực tế lưu trong `results/N06/environment.json`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py --group 6
```

Một lệnh trên tải dữ liệu nếu thiếu, chạy thí nghiệm/kiểm chứng, khóa mô hình bằng validation, đánh giá test, sinh bảng/hình và tài liệu. Xuất PDF tự động cần Microsoft Word trên Windows; script tạo một phiên Word ẩn. Trên hệ khác, dùng `--no-documents` cho kết quả số, sau đó mở DOCX bằng Word/LibreOffice để xuất PDF.

```powershell
# Chỉ phát triển/chọn mô hình trên validation; chưa đánh giá test
python run_all.py --group 6 --stage validation --no-documents

# Đánh giá cấu hình đã khóa, không huấn luyện/chọn lại
python run_all.py --group 6 --stage final

# Kiểm tra nhanh validation; xuất riêng N06_smoke, không phải kết quả nộp
python run_all.py --group 6 --smoke --no-documents

# Kiểm thử độc lập
python -m unittest discover -s tests -v

# Chỉ dựng lại tài liệu từ kết quả đã có
python -m src.documents --group 6

# Chạy các ô notebook để kiểm tra hình, rồi xuất HTML
python scripts/execute_notebook.py --group 6

# Sinh notebook Python/Matplotlib và kiểm tra với chỉ một tệp .ipynb
python -m reporting.plain_notebook --group 6

# Sinh bản giải B7 từng bước và bản Phụ lục A gọn 4 trang
python -m reporting.hand_worked --group 6

# Kiểm tra bằng chứng kỹ thuật và đóng gói (không kèm dữ liệu gốc)
python scripts/audit_submission.py --group 6
python scripts/package_submission.py --group 6
```

`--group` bắt buộc; không có seed ngầm. Mọi luồng ngẫu nhiên thực nghiệm dẫn xuất từ `[2032, stream_id]`. Riêng sáu mẫu B7 dùng đúng `default_rng(2032)` và `rng.choice` trong đề. Không thay mã nhóm để tìm kết quả đẹp.

## Dữ liệu và chống rò rỉ

- Nguồn gốc: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud ; tải không đăng nhập từ https://www.openml.org/d/1597.
- Tải riêng: `python data/download_data.py`. Hoặc đặt bản gốc `creditcard.csv` vào `data/`.
- Manifest tải ghi ngày UTC, số byte và SHA-256 của ARFF gốc và CSV chuyển đổi; giấy phép gốc ghi DbCL v1.0 theo đề. Ngày tải ban đầu: 25/11/2026.
- CSV tham chiếu: 165.307.723 byte; SHA-256 `ca56fd474a9b8bddf41b97387d04f18b8a116dd7c04315d6156e22b6c292ab0c`. ARFF nguồn: SHA-256 `fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a`.
- Gốc 284.807 dòng, 492 gian lận; loại 1.081 dòng trùng hoàn toàn (19 gian lận), còn 283.726 dòng / 473 gian lận. Train: 170.235/342; validation: 56.745/57; test: 56.746/74.
- Sắp xếp Time ổn định rồi chia 60/20/20; không shuffle trước chia. Mọi thống kê học trên train; resampling chỉ train. Time không xác nhận mốc nửa đêm, Amount không tự gán đơn vị USD/triệu đồng, không có CustomerID để làm RFM từng khách.
- Mô hình, đặc trưng và ngưỡng khóa trong `freeze_manifest.json` trước test. Script từ chối dùng mô hình đã khóa khi hash mã/dữ liệu/cấu hình đổi. Chạy lại cấu hình đã khóa là tái lập, không được dùng để chọn lại mô hình sau test.

## Thuật toán tự cài và quy ước quan trọng

- `src/optim_linear.py`: weighted BCE + L2, GD/SGD/mini-batch/momentum, finite differences. J là **trung bình** `a_i*BCE_i`; bias không L2. Đối chứng sklearn dùng `C=1/(lambda*n)`.
- `src/perceptron.py`: nhãn ±1, khởi tạo 0, sai khi `y*g<=0`. Pocket kiểm tra sau **mỗi lần cập nhật**, đúng slide 25 phần PLA-2. Đếm sớm theo khối không bỏ qua ứng viên có thể cải thiện. LP dùng constraint generation để tránh vượt RAM; chỉ kết luận khi có chứng cứ.
- `src/mlp.py`: forward/backward NumPy, sigmoid/tanh/ReLU, Xavier/He, weighted BCE, SGD/momentum, L2, dừng sớm. **W_code = W_slide chuyển vị**; các công thức trong hướng dẫn đã quy đổi. Mỗi batch có hai lớp và mỗi mẫu đúng một lần/epoch, không vô tình lấy mẫu trên thêm trên trọng số lớp.
- `src/features.py`: sáu biến mới, PCA bằng eigh, Fisher LDA, Fisher/correlation filtering. Fisher và z-score dùng phương sai chia n; PCA covariance chia n−1. L1 là bước chọn biến được phép dùng thư viện.
- `src/hand_calc.py`: tham chiếu tính bằng máy cho ba phần B7; nhóm phải tự tính tay độc lập.
- `src/evaluate.py`: AP, ROC-AUC, ngân sách cảnh báo, cost, beta correction và bootstrap ghép cặp 1.000 lần. Cost tính phí cho **TP+FP**. Bootstrap phân tầng giữ số mẫu mỗi lớp; các mô hình dùng chung multiplicity nên CI chênh lệch giữ đúng phép ghép cặp.

## Những lỗi/thử nghiệm chưa đạt cần báo cáo

Không chỉ giữ mô hình tốt nhất. Bảng và hình có các eta không phù hợp, dữ liệu không chuẩn hóa, khởi tạo 0/hằng số, không L2/không dừng sớm và FP/FN thực tế. Kết luận dựa trên đo được, không mặc định cấu hình nào phải thất bại.

`reporting/diagnostics.py` có bản BP2 **cố ý sai** bỏ đạo hàm kích hoạt theo MLP-2 trang 40(a), biểu đồ gradient-check trước–sau và chẩn đoán gradient biến mất. Mã sai được cô lập, không dùng huấn luyện mô hình cuối. `development_issue_log.json` phân biệt nó với lỗi phát triển thật (ReLU kink và LP vượt RAM).

## Bảng/hình/công thức cần đưa vào báo cáo

Mở `docs/DANH_MUC_BAO_CAO_N06.xlsx`: 49 mục bằng chứng, 30 nhóm công thức và nguồn 7 tệp slide (430 trang). Mỗi mục ghi tiêu chí B/R, chương báo cáo, trang slide, tệp kết quả và lưu ý. Sheet `Ra_soat_lai_slide` ghi 21 nhóm yêu cầu/ghi chú đã rà lại, phần vừa thêm và lý do không áp dụng các bài tập riêng. Bản quét từng trang nằm trong `docs/quyet_het_slide.csv`. Bộ slide được cung cấp chưa có mục 4.4–4.5; PCA/LDA vẫn bắt buộc theo đề.

`results/N06/artifact_index.json` và `results/N06/tables/Phu_luc_D_truy_vet.csv` ánh xạ **mọi hình/bảng** với caption, mã tiêu chí, hàm sinh và SHA-256. Hình ở `figures/`, số liệu gốc ở `tables/`. Tên hình/bảng trong bản thảo phải thống nhất khi nhóm điều chỉnh bố cục.

Sản phẩm trong `deliverables/N06/`:

- `HMNC_BCCD_N06_De1.docx/.pdf`: khung bằng chứng có phần thân 35 trang và phụ lục 15 trang, đúng giới hạn đề; nhóm tự viết phần phân tích và hoàn thiện tính tay.
- `HMNC_TienDo_N06_De1.docx/.pdf`: bản tiến độ 3 trang để kiểm tra trước mốc 30/11/2026.
- `HuongDan_Bang_Hinh_CongThuc.docx/.pdf`: hướng dẫn chi tiết các bảng/hình/công thức và bẫy áp dụng slide.
- `HMNC_Slide_N06_De1.pptx`: 14 slide, có speaker notes phân người và thời lượng khoảng 12 phút.
- `HMNC_N06_Matplotlib.html`: bản xem notebook hiện tại trong trình duyệt, có hình nhúng sẵn.
- `HMNC_B7_N06_TinhToanTungBuoc.docx/.pdf`: bản giải mẫu B7 chi tiết 10 trang, có số thay vào, gradient, cập nhật và kiểm tra sai phân hữu hạn.
- `HMNC_B7_N06_PhuLucA_4Trang.docx/.pdf`: bản giải B7 gọn đúng 4 trang để nhóm kiểm tra, điều chỉnh và bố trí vào Phụ lục A. Các bản giải có khai báo AI hỗ trợ; không xác nhận thay việc nhóm đã tự tính hoặc hiểu bài.

Kiểm tra notebook gộp được ghi trong `deliverables/N06/combined_notebook_manifest.json`; các phép tính độc lập B7 và số liệu đủ độ chính xác ở `deliverables/N06/HMNC_B7_N06_SoLieuVaKiemTra.json`.

Lượt đầy đủ ban đầu đã đo **503,30 giây (8 phút 23 giây)** trên CPU nêu trên, không tính tải dữ liệu. Lượt chạy lại độc lập trong `.venv_verify` mất 442,07 giây cho toàn bộ thí nghiệm; mọi mảng dự đoán khớp chính xác. Lần rà lại slide bổ sung bảng/giải thích và minh họa toán học, giữ nguyên mô hình/ngưỡng/dự đoán đã khóa. Notebook hiện chạy 73 ô mã, vẽ lại 27 hình bằng Matplotlib, không có ô lỗi. PDF hiện có 35 trang phần thân và 15 trang phụ lục; tổng 57 trang gồm phần đầu và tài liệu tham khảo. Chi tiết trong `docs/kiem_tra_ky_thuat.json`, `docs/kiem_tra_tai_lap_moi_truong_moi.json` và các manifest.

Điền `team.json` bằng danh tính thật trước khi dựng lại tài liệu. Tỷ lệ đóng góp/chữ ký phải được nhóm xác nhận, tổng đóng góp 100%. Không tự ghi đã đọc giáo trình nếu chưa đọc.

Trạng thái hồ sơ nộp và các phần còn cần nhóm hoàn thiện được ghi riêng trong `docs/trang_thai_ho_so.json`. Các kiểm tra kỹ thuật đạt không thay thế bài tính tay, nội dung nhóm tự viết, việc đọc tài liệu hoặc xác nhận đóng góp thực tế.

## Mốc nộp và kiểm tra cuối

Theo đề: đăng ký 11/11/2026; tiến độ 30/11/2026; hồ sơ 25/12/2026; bảo vệ 30/12/2026 (đối chiếu thông báo lớp). Report: A4, Times New Roman 13, giãn 1,3, lề trái 3 cm và các lề còn lại 2 cm; phần thân 25–35 trang, phụ lục ≤15 trang; slide ≤15.

Trước nộp, nhóm cần tự hoàn thiện nhận xét từng hình/bảng, ba phần tính tay, bốn câu hỏi kết luận, trích dẫn [1]–[4], danh tính/chữ ký, khai báo AI và lịch sử commit thật. Mỗi người phải giải thích được mọi đoạn mã thuộc phần lõi. Thư mục hiện là mã tham chiếu AI hỗ trợ, không phải chứng cứ về đóng góp của bốn sinh viên.
