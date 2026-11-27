"""Build worked B7 solutions from the assigned samples, without changing models.

These are AI-assisted worked examples, not evidence of student authorship.
Every numerical block is independently recomputed before a document is written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reporting.documents import f4, page, write_docx
from src.common import Config, save_json, sha256
from src.data_prep import FEATURES, prepare_data


def calculate(root, result, group):
    ref = json.loads((result / "Phu_luc_A_computed_reference.json").read_text(encoding="utf-8"))
    train = prepare_data(root / "data" / "creditcard.csv").train
    raw, y = train[FEATURES].to_numpy(float), train.Class.to_numpy(int)
    pos, neg = raw[y == 1], raw[y == 0]
    fisher = (pos.mean(0)-neg.mean(0))**2 / (pos.var(0)+neg.var(0)+1e-12)
    columns = np.argsort(-fisher, kind="stable")[:2]
    rng = np.random.default_rng(2026+group)
    p = rng.choice(np.flatnonzero(y == 1), 3, replace=False)
    n = rng.choice(np.flatnonzero(y != 1), 3, replace=False)
    idx = np.array([p[0], n[0], p[1], n[1], p[2], n[2]])
    mu, sd = raw.mean(0)[columns], raw.std(0)[columns]
    x, labels = (raw[idx][:, columns]-mu)/sd, y[idx]
    checks = []

    def check(name, actual, expected, tolerance=1e-10):
        error = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        checks.append(dict(name=name, max_abs_error=error, tolerance=tolerance, passed=error <= tolerance))
        if error > tolerance:
            raise AssertionError(f"B7 {name}: {error} > {tolerance}")

    check("seed and assigned indices", idx, ref["train_indices"], 0)
    check("selected feature indices", columns, ref["feature_indices"], 0)
    check("standardised six samples", x, ref["samples"])
    check("source rows", train.source_row.to_numpy()[idx], ref["source_rows"], 0)
    extended = np.c_[x, np.ones(6)]
    residual = .5-labels
    contributions = extended*residual[:, None]
    gradient = contributions.sum(0)/6
    theta = -.1*gradient
    logits = extended@theta
    probs = 1/(1+np.exp(-logits))
    losses = np.logaddexp(0, logits)-labels*logits
    for name, actual in [("gradient", gradient), ("new_parameters", theta),
                         ("prediction_after", probs), ("loss_after", losses.mean())]:
        check("logistic "+name, actual, ref["logistic"][name])
    w, pla = np.zeros(3), []
    for i, (row, label) in enumerate(zip(extended, 2*labels-1)):
        g = float(row@w)
        before = w.copy()
        if label*g <= 0:
            w += label*row
        step = dict(step=i+1, y=int(label), g=g, y_g=float(label*g), update=bool(label*g <= 0),
                    before=before, after=w.copy())
        pla.append(step)
        saved = ref["pla_steps"][i]
        check(f"PLA step {i+1}", [g, label*g, *w], [saved["g"], saved["y_g"], saved["w1"], saved["w2"], saved["bias"]])
    sample, target = x[0], int(labels[0])
    W = np.array([[.2, -.3], [.4, .1]])
    v, b, c = np.array([.5, -.6]), np.zeros(2), 0.
    sigmoid = lambda z: 1/(1+np.exp(-z))
    z1 = W@sample+b
    a = sigmoid(z1)
    z2 = float(v@a+c)
    pred = float(sigmoid(z2))
    d2 = pred-target
    d1 = d2*v*a*(1-a)
    gradients = np.r_[np.outer(d1, sample).ravel(), d1, d2*a, d2]
    initial = np.r_[W.ravel(), b, v, c]
    updated = initial-.5*gradients

    def mlp_loss(parameters):
        z = float(parameters[6:8]@sigmoid(parameters[:4].reshape(2, 2)@sample+parameters[4:6])+parameters[8])
        return float(np.logaddexp(0, z)-target*z)

    eps, fd = 1e-5, []
    for j in range(9):
        plus, minus = initial.copy(), initial.copy()
        plus[j] += eps
        minus[j] -= eps
        jp, jm = mlp_loss(plus), mlp_loss(minus)
        fd.append(dict(plus_loss=jp, minus_loss=jm, numerical=(jp-jm)/(2*eps), analytical=float(gradients[j])))
    mlp = dict(z1=z1, a1=a, z2=z2, prediction=pred, loss=mlp_loss(initial), delta2=d2, delta1=d1,
               dW1=gradients[:4].reshape(2, 2), db1=d1, dw2=gradients[6:8], db2=d2,
               W1_new=updated[:4].reshape(2, 2), b1_new=updated[4:6], w2_new=updated[6:8],
               b2_new=updated[8], loss_after=mlp_loss(updated))
    for name, value in mlp.items():
        check("MLP "+name, value, ref["mlp"][name])
    check("MLP finite differences (all nine parameters)", [r["numerical"] for r in fd], gradients, 1e-6)
    center = x.mean(0)
    D = x-center
    scatter = D.T@D
    cov = scatter/5
    trace, determinant = float(np.trace(cov)), float(np.linalg.det(cov))
    eigenvalues = np.array([(trace+np.sqrt(trace**2-4*determinant))/2,
                            (trace-np.sqrt(trace**2-4*determinant))/2])
    vectors = []
    for value in eigenvalues:
        vector = np.array([1., (value-cov[0, 0])/cov[0, 1]])
        vector /= np.linalg.norm(vector)
        if vector[np.argmax(abs(vector))] < 0:
            vector *= -1
        vectors.append(vector)
    V = np.column_stack(vectors)
    mp, mn = x[labels == 1].mean(0), x[labels == 0].mean(0)
    class_centered = np.where(labels[:, None] == 1, x-mp, x-mn)
    swp = (x[labels == 1]-mp).T@(x[labels == 1]-mp)
    swn = (x[labels == 0]-mn).T@(x[labels == 0]-mn)
    sw = swp+swn
    ridge = 1e-3 if np.linalg.matrix_rank(sw) < 2 else 0.
    A = sw+ridge*np.eye(2)
    det_sw = float(np.linalg.det(A))
    inverse = np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]])/det_sw
    delta = mp-mn
    u = inverse@delta
    direction = u/np.linalg.norm(u)
    if direction@delta < 0:
        direction *= -1
    projections = x@direction
    reduction = dict(mean=center, covariance=cov, eigenvalues=eigenvalues, eigenvectors_columns=V,
                     explained_variance_ratio=eigenvalues/eigenvalues.sum(), first_projection=(D[0]@V)[None, :],
                     m_positive=mp, m_negative=mn, SW=sw, ridge=ridge, lda_direction=direction, lda_projection=projections)
    for name, value in reduction.items():
        check("PCA/LDA "+name, value, ref["pca_lda"][name])
    return dict(group=group, seed=2026+group, features=[FEATURES[j] for j in columns], train_n=len(train),
                fisher=fisher[columns], train_mean=mu, train_sd=sd, indices=idx, source_rows=train.source_row.to_numpy()[idx],
                raw_samples=raw[idx][:, columns], x=x, labels=labels, residual=residual, contributions=contributions,
                gradient=gradient, theta=theta, logits=logits, probs=probs, losses=losses, pla=pla, mlp=mlp,
                parameter_names=["W¹₁₁", "W¹₁₂", "W¹₂₁", "W¹₂₂", "b¹₁", "b¹₂", "w²₁", "w²₂", "b²"],
                initial=initial, gradients=gradients, updated=updated, finite_differences=fd, pca_lda=reduction,
                centered=D, scatter=scatter, covariance_trace=trace, covariance_determinant=determinant,
                class_centered=class_centered, SW_positive=swp, SW_negative=swn, delta_means=delta,
                SW_determinant=det_sw, SW_inverse=inverse, lda_unnormalised=u, checks=checks,
                provenance="AI-assisted worked solution; numerical checks do not certify independent student handwork.")


def fmt(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return f4(value)


def block(title, columns, rows):
    return dict(title=title, columns=columns, rows=rows, decimals=4)


def solution_pages(d, compact=False):
    x, y, m, r = d["x"], d["labels"], d["mlp"], d["pca_lda"]
    F = fmt
    notice = "Bản giải mẫu do AI hỗ trợ. Nhóm kiểm tra, luyện lại phép tính và khai báo nguồn hỗ trợ khi sử dụng."
    rounding = "Hiển thị 4 chữ số thập phân; giữ đủ độ chính xác ở bước trung gian. JSON kèm theo lưu số đầy đủ để đối chiếu ≤10⁻⁴."
    setup = [notice, f"Theo B7.1–B7.3, trang 8–9 PDF; nhóm {d['group']:02d}, SEED={d['seed']}. Chọn 3 mẫu dương rồi 3 mẫu âm bằng default_rng; ghép +,−,+,−,+,−. Chỉ số đếm từ 0.",
             f"Hai biến Fisher cao nhất: {d['features']}; F={F(d['fisher'])}. Z-score trên {d['train_n']} mẫu train: μ={F(d['train_mean'])}, σ={F(d['train_sd'])}, phương sai chia n.",
             "x₁=(V14−μV14)/σV14; x₂=(V4−μV4)/σV4. Không fit lại scaler trên sáu mẫu. "+rounding]
    samples = block("Bảng A.1. Sáu mẫu đã chuẩn hóa", ["i", "Index train", "Dòng gốc", "y", "x₁", "x₂"],
                    [[i+1, int(d["indices"][i]), int(d["source_rows"][i]), int(y[i]), F(x[i, 0]), F(x[i, 1])] for i in range(6)])
    log = ["B7.1a — Logistic: x̃=(x₁,x₂,1), θ=(w₁,w₂,b)=0, η=0,1; BCE trung bình không trọng số, không L2.",
           "pᵢ=σ(x̃ᵢᵀθ)=0,5000; J⁰=−ln(0,5)=0,6931. r=p−y=(−0,5;0,5;−0,5;0,5;−0,5;0,5).",
           f"Σ rᵢx̃ᵢ={F(d['contributions'].sum(0))}; ∇J=(1/6)Σ rᵢx̃ᵢ={F(d['gradient'])}.",
           f"θ¹=θ⁰−0,1∇J={F(d['theta'])}; p¹={F(d['probs'])}.",
           f"J¹=(1/6)Σ BCE(yᵢ,pᵢ¹)={F(d['losses'].mean())}. Loss giảm từ 0,6931; chưa kết luận mô hình đã hội tụ."]
    pla = ["B7.1b — PLA: nhãn t=2y−1, x̃=(x₁,x₂,1), θ=0. Đề không cố định η cho PLA; chọn η=1 và công bố rõ.",
           "Tính g=θᵀx̃ bằng θ hiện tại; nếu t·g≤0: θ←θ+t·x̃. Mọi cập nhật thực hiện trước khi xét mẫu tiếp theo.",
           f"Bước 1: g=0 nên θ¹=0+1·({F(x[0,0])};{F(x[0,1])};1)={F(d['pla'][0]['after'])}.",
           f"Bước 2: g={F(d['pla'][1]['g'])}>0, t=−1 nên cập nhật: θ²=θ¹−({F(x[1,0])};{F(x[1,1])};1)={F(d['pla'][1]['after'])}.",
           "Bước 3–6 đều có t·g>0, giữ nguyên θ. θ cuối epoch chỉ phân loại đúng sáu mẫu này; không suy ra toàn train khả tách."]
    pla_table = block("Bảng A.2. Từng bước của một epoch PLA", ["i", "t", "g", "t·g", "Đổi?", "(w₁;w₂;b) sau bước"],
                      [[s["step"], s["y"], F(s["g"]), F(s["y_g"]), "Có" if s["update"] else "Không", F(s["after"])] for s in d["pla"]])
    forward = ["B7.2 — Một mẫu đầu tiên: x="+F(x[0])+", y=1. Tầng ẩn và tầng ra sigmoid, BCE, η=0,5.",
               "W¹=[[0,2;−0,3];[0,4;0,1]], b¹=(0;0); w²=(0,5;−0,6), b²=0. Hàng của W¹ là một nơron, như đề.",
               f"z¹₁=0,2×({F(x[0,0])})−0,3×({F(x[0,1])})={F(m['z1'][0])}; a¹₁=σ(z¹₁)={F(m['a1'][0])}.",
               f"z¹₂=0,4×({F(x[0,0])})+0,1×({F(x[0,1])})={F(m['z1'][1])}; a¹₂=σ(z¹₂)={F(m['a1'][1])}.",
               f"z²=0,5a¹₁−0,6a¹₂={F(m['z2'])}; p=σ(z²)={F(m['prediction'])}; J=−ln(p)={F(m['loss'])}."]
    backward = [f"BP1: δ²=∂J/∂z²=p−y={F(m['delta2'])}.",
                f"BP2: δ¹=(w²δ²)⊙a¹⊙(1−a¹)={F(m['delta1'])}. Dùng trọng số cũ khi tính mọi gradient.",
                f"δ¹₁=({F(m['delta2'])})×0,5×({F(m['a1'][0])})×(1−{F(m['a1'][0])})={F(m['delta1'][0])}.",
                f"δ¹₂=({F(m['delta2'])})×(−0,6)×({F(m['a1'][1])})×(1−{F(m['a1'][1])})={F(m['delta1'][1])}.",
                f"BP3: ∇b¹=δ¹; ∇b²=δ². BP4: ∇W¹=δ¹xᵀ={F(m['dW1'])}; ∇w²=δ²a¹={F(m['dw2'])}.",
                f"Ví dụ ∂J/∂W¹₁₁=δ¹₁x₁=({F(m['delta1'][0])})×({F(x[0,0])})={F(m['dW1'][0,0])}."]
    update = ["Cập nhật đồng thời θ⁺=θ−0,5∇J, không chính quy hóa và không trọng số lớp trong ví dụ B7.",
              f"W¹⁺={F(m['W1_new'])}; b¹⁺={F(m['b1_new'])}; w²⁺={F(m['w2_new'])}; b²⁺={F(m['b2_new'])}.",
              f"Forward lại cùng mẫu với tất cả tham số mới: J⁺={F(m['loss_after'])}, giảm từ {F(m['loss'])}."]
    fd = d["finite_differences"][0]
    finite = ["Sai phân trung tâm: gnum=[J(θ+εeⱼ)−J(θ−εeⱼ)]/(2ε), ε=10⁻⁵. Chỉ thay một tham số; giữ mọi tham số khác ở giá trị cũ.",
              f"Với W¹₁₁: J₊={fd['plus_loss']:.12f}, J₋={fd['minus_loss']:.12f}; gnum={fd['numerical']:.10f}; giải tích={fd['analytical']:.10f}.",
              f"Sai khác tuyệt đối={abs(fd['numerical']-fd['analytical']):.3e}. Hai loss giữ thêm chữ số ở đây để tránh triệt tiêu khi kiểm tra; các đáp số chính hiển thị 4 số lẻ."]
    params = block("Bảng A.3. Toàn bộ tham số, gradient và cập nhật MLP", ["Tham số", "Cũ", "Gradient", "Mới"],
                   [[name, F(old), F(g), F(new)] for name, old, g, new in zip(d["parameter_names"], d["initial"], d["gradients"], d["updated"])])
    pcabase = [f"B7.3 — PCA trên sáu mẫu đã z-score theo train. Trung bình riêng của sáu mẫu: x̄=(1/6)Σxᵢ={F(r['mean'])}.",
               f"Dᵢ=xᵢ−x̄. Ví dụ D₁={F(d['centered'][0])}; DᵀD={F(d['scatter'])}.",
               f"C=(DᵀD)/(n−1)=(DᵀD)/5={F(r['covariance'])}. PCA chỉ trừ trung bình sáu mẫu; không z-score lần thứ hai."]
    pcaeig = [f"Giải det(C−λI)=0: λ²−tr(C)λ+det(C)=0, với tr(C)={F(d['covariance_trace'])}, det(C)={F(d['covariance_determinant'])}.",
              f"λ₁,₂=[tr(C)±√(tr(C)²−4det(C))]/2={F(r['eigenvalues'])}, sắp giảm dần.",
              "Cho v₁=1, giải hàng đầu (C₁₁−λ)v₁+C₁₂v₂=0, được v₂=(λ−C₁₁)/C₁₂. Sau đó chia chuẩn Euclid.",
              f"Hai vector riêng theo cột V={F(r['eigenvectors_columns'])}. Đổi dấu để phần tử có |giá trị| lớn nhất dương; mỗi vector có chuẩn 1.",
              f"EVRⱼ=λⱼ/(λ₁+λ₂)={F(r['explained_variance_ratio'])}; PC1 giải thích {100*r['explained_variance_ratio'][0]:.4f}% phương sai.",
              f"Mẫu đầu: z₁=(x₁−x̄)ᵀv₁={F(r['first_projection'][0,0])}; z₂=(x₁−x̄)ᵀv₂={F(r['first_projection'][0,1])}."]
    ldabase = [f"LDA dùng cùng sáu mẫu và nhãn ±1: m₊=(x₁+x₃+x₅)/3={F(r['m_positive'])}; m₋=(x₂+x₄+x₆)/3={F(r['m_negative'])}.",
               f"Δm=m₊−m₋={F(d['delta_means'])}. Trong mỗi lớp dᵢ=xᵢ−m_lớp.",
               f"S₊=Σ₊dᵢdᵢᵀ={F(d['SW_positive'])}; S₋=Σ₋dᵢdᵢᵀ={F(d['SW_negative'])}.",
               f"SW=S₊+S₋={F(r['SW'])}. Đây là tổng scatter, không chia n hoặc n−1."]
    ldaend = [f"det(SW)={F(d['SW_determinant'])}; hạng=2, không suy biến nên ridge={F(r['ridge'])}. Chỉ cộng 10⁻³I nếu SW suy biến.",
              f"Nghịch đảo ma trận 2×2: SW⁻¹=(1/detSW)×[[SW₂₂;−SW₁₂];[−SW₂₁;SW₁₁]]={F(d['SW_inverse'])}.",
              f"u=SW⁻¹Δm={F(d['lda_unnormalised'])}; ‖u‖={F(np.linalg.norm(d['lda_unnormalised']))}; w=u/‖u‖={F(r['lda_direction'])}.",
              "Chọn dấu sao cho wᵀ(m₊−m₋)>0. LDA chiếu zᵢ=wᵀxᵢ, giữ cùng gốc tọa độ như mã; không trừ x̄ trong phép chiếu này.",
              f"Ví dụ z₁=({F(r['lda_direction'][0])})×({F(x[0,0])})+({F(r['lda_direction'][1])})×({F(x[0,1])})={F(r['lda_projection'][0])}."]
    projections = block("Bảng A.4. Chiếu LDA cả sáu mẫu", ["i", "y", "wᵀxᵢ"], [[i+1, int(y[i]), F(r["lda_projection"][i])] for i in range(6)])
    if compact:
        return [page("Phụ lục A.1 — Sáu mẫu và Logistic", setup[:1]+setup[2:]+log, table=samples),
                page("Phụ lục A.2 — Một epoch PLA", pla, table=pla_table),
                page("Phụ lục A.3 — MLP 2–2–1", [forward[0], forward[1],
                     f"Forward: z¹={F(m['z1'])}; a¹={F(m['a1'])}; z²={F(m['z2'])}; p={F(m['prediction'])}; J={F(m['loss'])}.",
                     backward[0], backward[1], backward[4], update[2], finite[0],
                     f"W¹₁₁: giải tích={F(fd['analytical'])}; sai phân={F(fd['numerical'])}; |sai khác|={abs(fd['numerical']-fd['analytical']):.3e}."], table=params),
                page("Phụ lục A.4 — PCA và LDA", [pcabase[0], pcabase[2], pcaeig[0],
                     f"λ={F(r['eigenvalues'])}; V (cột)={F(r['eigenvectors_columns'])}; dấu theo phần tử |v| lớn nhất dương.",
                     f"EVR={F(r['explained_variance_ratio'])}; chiếu mẫu đầu PCA={F(r['first_projection'][0])}.",
                     ldabase[0], ldabase[3], ldaend[0],
                     f"w∝SW⁻¹(m₊−m₋), ‖w‖=1: w={F(r['lda_direction'])}; zᵢ=wᵀxᵢ."], table=projections)]
    logrows = [[i+1, F(d["residual"][i]), F(d["contributions"][i,0]), F(d["contributions"][i,1]),
                F(d["logits"][i]), F(d["probs"][i]), F(d["losses"][i])] for i in range(6)]
    centeredrows = [[i+1, F(a), F(b), F(a*a), F(a*b), F(b*b)] for i, (a, b) in enumerate(d["centered"])]
    classrows = [[i+1, "+" if y[i] else "−", F(a), F(b), F(a*a), F(a*b), F(b*b)] for i, (a, b) in enumerate(d["class_centered"])]
    return [page("B7 — Dữ liệu và quy ước", setup, table=samples),
            page("B7.1a — Một bước Logistic batch GD", log+["Trong bảng, r và r·x được tính trước cập nhật; z¹, p¹ và ℓ¹ được tính sau cập nhật. Tổng cột r·x chia 6 cho gradient; tổng ℓ¹ chia 6 cho loss mới."],
                 table=block("Bảng 2. Đóng góp gradient và forward sau cập nhật", ["i", "r", "r·x₁", "r·x₂", "z¹", "p¹", "ℓ¹"], logrows)),
            page("B7.1b — Một epoch PLA", pla, table=pla_table),
            page("B7.2 — Lan truyền thuận", forward+["Vì y=1 nên BCE chỉ còn −ln(p). Không thay sigmoid ở đầu ra bằng hàm ngưỡng: cần xác suất để tính loss và đạo hàm.", "Ở dạng hàng nơron của đề: z¹=W¹x+b¹. Trong src/mlp.py, mẫu nằm theo hàng nên ma trận lưu chuyển vị; hai cách cho cùng kết quả."],
                 table=block("Bảng 4. Kích hoạt và đạo hàm tầng ẩn", ["Nơron", "z¹", "a¹", "a¹(1−a¹)"], [[j+1,F(m["z1"][j]),F(m["a1"][j]),F(m["a1"][j]*(1-m["a1"][j]))] for j in range(2)])),
            page("B7.2 — BP1–BP4 và cập nhật", backward+update, table=params),
            page("B7.2 — Kiểm chứng sai phân hữu hạn", finite+["Bảng kiểm tra thêm cả 9 tham số. Đây là kiểm chứng số của bản giải, không phải xác nhận nhóm đã tự tính.", "Các lỗi cần tránh: quên σ′ ở BP2; dùng trọng số đã cập nhật để tính δ tầng trước; nhân thêm σ′ đầu ra dù BCE+sigmoid đã rút gọn δ=p−y; áp trọng số lớp hoặc L2 của mô hình chính vào B7.", "Có thể giải thích dấu cập nhật: với mẫu y=1 nhưng p<0,5, δ²<0 nên bias đầu ra tăng; xác suất đúng tăng và BCE giảm."],
                 table=block("Bảng 6. Gradient giải tích và sai phân", ["Tham số", "Giải tích", "Sai phân", "Sai khác tuyệt đối"], [[name,F(row["analytical"]),F(row["numerical"]),f"{abs(row['numerical']-row['analytical']):.3e}"] for name,row in zip(d["parameter_names"],d["finite_differences"])])),
            page("B7.3 — PCA: trung bình và hiệp phương sai", pcabase+["C₁₁=ΣDᵢ₁²/5; C₁₂=ΣDᵢ₁Dᵢ₂/5; C₂₂=ΣDᵢ₂²/5; C₂₁=C₁₂. Cộng từng cột tích trong bảng rồi chia 5 để kiểm tra."],
                 table=block("Bảng 7. Sáu mẫu sau khi trừ trung bình", ["i", "Dᵢ₁", "Dᵢ₂", "Dᵢ₁²", "Dᵢ₁Dᵢ₂", "Dᵢ₂²"], centeredrows)),
            page("B7.3 — PCA: trị riêng và phép chiếu", pcaeig+["Kiểm tra Cvⱼ=λⱼvⱼ; v₁ᵀv₂=0; ‖vⱼ‖=1. Đổi dấu cả vector và tọa độ chiếu vẫn là cùng nghiệm PCA, nhưng đề yêu cầu thống nhất quy tắc dấu.", "PCA tìm phương sai lớn mà không dùng nhãn. Trên ví dụ sáu mẫu, giữ PC1 giữ khoảng 93,28% phương sai; điều này chưa chứng minh giữ được thông tin phân lớp trên toàn dữ liệu."],
                 table=block("Bảng 8. Các thành phần chính", ["PC", "λ", "v₁", "v₂", "EVR"], [[j+1,F(r["eigenvalues"][j]),F(r["eigenvectors_columns"][0,j]),F(r["eigenvectors_columns"][1,j]),F(r["explained_variance_ratio"][j])] for j in range(2)])),
            page("B7.3 — LDA: trung bình lớp và SW", ldabase+["Với mỗi dòng, cộng các tích d₁², d₁d₂, d₂² theo lớp để ra S₊, S₋; cộng cả hai lớp để ra SW. SW có đối xứng và không chia số mẫu.", "LDA sử dụng nhãn để ưu tiên chênh lệch trung bình so với độ phân tán trong lớp. Hai lớp chỉ có một hướng phân biệt."],
                 table=block("Bảng 9. Độ lệch so với trung bình lớp", ["i", "Lớp", "d₁", "d₂", "d₁²", "d₁d₂", "d₂²"], classrows)),
            page("B7.3 — LDA: hướng đơn vị và chiếu", ldaend+[f"Đối chiếu tự động {len(d['checks'])} nhóm phép tính với tham chiếu hiện có: đều đạt. Sai số gradient sai phân lớn nhất={max(abs(row['numerical']-row['analytical']) for row in d['finite_differences']):.3e}.", "Giới hạn: sáu mẫu phục vụ kiểm tra công thức; không dùng kết quả này để chọn mô hình hoặc khẳng định kết quả toàn bộ tập huấn luyện.", "Nguồn số liệu: results/N06/Phu_luc_A_computed_reference.json và data/creditcard.csv; script dựng: reporting/hand_worked.py. Bản gọn 4 trang được tạo riêng để nhóm kiểm tra và bố trí vào Phụ lục A."], table=projections)]


def build_hand_worked(root, result, cfg):
    root, result = Path(root).resolve(), Path(result).resolve()
    d = calculate(root, result, cfg.group)
    destination = root / "deliverables" / f"N{cfg.group:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    footer = f"Nhóm {cfg.group:02d} · SEED {cfg.seed} · Bản giải mẫu B7 có hỗ trợ AI"
    names = []
    for suffix, compact in [("TinhToanTungBuoc", False), ("PhuLucA_4Trang", True)]:
        path = destination / f"HMNC_B7_N{cfg.group:02d}_{suffix}.docx"
        write_docx(solution_pages(d, compact), path, footer=footer)
        names.append(path)
    save_json(destination / f"HMNC_B7_N{cfg.group:02d}_SoLieuVaKiemTra.json", d)
    save_json(destination / "b7_build_manifest.json", dict(group=cfg.group, seed=cfg.seed, numerical_checks=len(d["checks"]),
              all_numerical_checks_passed=all(row["passed"] for row in d["checks"]),
              sources={"reference_sha256": sha256(result / "Phu_luc_A_computed_reference.json")},
              documents={p.name:sha256(p) for p in names}, student_handwork_certified=False))
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, required=True)
    cfg = Config(parser.parse_args().group)
    root = Path(__file__).resolve().parents[1]
    for path in build_hand_worked(root, root / "results" / f"N{cfg.group:02d}", cfg):
        print(path)
