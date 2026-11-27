"""Controlled failure demonstrations and report evidence; never select on test.

Intentionally broken code is isolated in MissingActivationDerivative below.
It is used only to show that gradient checks reject a specific BP2 mistake.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.artifacts import Artifacts
from src.common import Config, balanced_weights, sigmoid, stratified_subset
from src.data_prep import FEATURES, prepare_data
from src.features import ZScore, fisher_scores
from src.mlp import MLP


class MissingActivationDerivative(MLP):
    """Intentionally wrong BP2 for a clearly labelled diagnostic experiment."""
    def loss_grad(self, X, y, sample_weight=None):
        loss = self.loss(X, y, sample_weight)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        a, z = self.forward(X)
        delta = sw[:, None]*(a[-1]-y)/len(y)
        dw, db = [None]*len(self.weights_), [None]*len(self.biases_)
        for layer in range(len(self.weights_)-1, -1, -1):
            dw[layer] = a[layer].T@delta + self.l2*self.weights_[layer]
            db[layer] = delta.sum(axis=0)
            if layer:
                delta = delta@self.weights_[layer].T  # DELIBERATE ERROR: missing phi'(z).
        return loss, dw, db


def gradient_failure_demo(cfg, out):
    rng = cfg.rng(7000)
    X = rng.normal(size=(6, 3))
    y = np.array([1, 0, 1, 0, 1, 0])
    rows = []
    for label, cls in [("Correct_BP2", MLP), ("Deliberately_missing_phi_prime", MissingActivationDerivative), ("Restored_BP2", MLP)]:
        model = cls(hidden=(4, 3), activation="sigmoid", init="xavier", seed=cfg.seed, l2=0.001).initialize(3)
        for row in model.gradient_check(X, y):
            rows.append({"case": label, **row})
    if not all(r["passed"] for r in rows if r["case"] != "Deliberately_missing_phi_prime"):
        raise AssertionError("Restored backward gradient did not pass")
    if all(r["passed"] for r in rows if r["case"] == "Deliberately_missing_phi_prime"):
        raise AssertionError("Controlled BP2 bug was not detected")
    out.table("Bang_5_6_BP2_error_before_after", rows, "B5.2 slide3b.40", "Controlled failure: omit phi prime in BP2, detect the error, then restore the correct formula", "reporting.diagnostics.gradient_failure_demo")
    fig, ax = plt.subplots(figsize=(8, 4))
    frame = pd.DataFrame(rows)
    names = frame.parameter.unique()
    for i, label in enumerate(frame.case.unique()):
        values = frame.loc[frame.case == label, "relative_error"].to_numpy()
        ax.bar(np.arange(len(names))+(i-1)*0.25, np.maximum(values, 1e-16), width=0.25, label=label)
    ax.axhline(1e-6, color="red", linestyle="--", label="Required 1e-6")
    ax.set(yscale="log", ylabel="Relative gradient error", xlabel="Parameter block", title="Controlled backward error: before / after repair")
    ax.set_xticks(np.arange(len(names)), names)
    ax.legend(fontsize=7)
    out.figure("Hinh_5_3_BP2_before_after", fig, "B5.2 slide3b.23 slide3b.40", "Deliberately induced diagnostic fault; not an alleged historical student mistake", "reporting.diagnostics.gradient_failure_demo")


def supplemental_evidence(split, cfg, result):
    out = Artifacts(result)
    train = split.train
    X = train[FEATURES].to_numpy(dtype=float)
    y = train.Class.to_numpy()
    idx = stratified_subset(y, cfg.aux_size, cfg.rng(101))
    raw, labels = X[idx], y[idx]
    scaled = ZScore().fit(train[FEATURES]).transform(raw)
    from reporting.slide_review import add_evidence
    add_evidence(cfg, out, scaled, labels)
    # Quantitative observations are computed from train, not invented prose.
    medians = train.groupby("Class").Amount.median()
    hours = np.histogram(train.Time.to_numpy()/3600, bins=np.arange(49))[0]
    active = hours[hours > 0]
    vc = train[[f"V{i}" for i in range(1, 29)]].corr().to_numpy()
    pairs = np.triu(abs(vc), 1)
    first, second = np.unravel_index(np.argmax(pairs), pairs.shape)
    ranking = pd.read_csv(out.tables/"Bang_3_2_fisher_ranking.csv")
    original_rank = ranking[ranking.feature.isin(FEATURES)].sort_values("Fisher", ascending=False)
    selected = pd.concat([original_rank.head(2), original_rank.tail(1)])
    loadings = pd.read_csv(out.tables/"Bang_3_4_pca_loadings.csv")
    component_notes = []
    vn = lambda value, digits=4: f"{value:.{digits}f}".replace(".",",")
    integer = lambda value: f"{value:,}".replace(",",".")
    for component in ["PC1_loading", "PC2_loading"]:
        part = loadings.iloc[np.argsort(-abs(loadings[component].to_numpy()))[:3]]
        component_notes.append(component[:3]+": "+", ".join(f"{row.feature} ({vn(getattr(row, component))})" for row in part.itertuples()))
    out.json("eda_quantitative_notes", {
        "labels": f"Train có {integer(int(y.sum()))}/{integer(len(y))} giao dịch gian lận ({vn(y.mean()*100)}%); luôn đoán hợp lệ đạt accuracy {vn((1-y.mean())*100)}% nhưng recall bằng 0.",
        "amount": f"Trung vị Amount của lớp hợp lệ là {vn(medians.loc[0])}, lớp gian lận là {vn(medians.loc[1])}, theo đơn vị tiền của dữ liệu. Giữ các giao dịch lớn vì chúng có thể làm tăng chi phí bỏ sót.",
        "time": f"Các khoảng giờ có giao dịch trên train chứa từ {integer(active.min())} đến {integer(active.max())} giao dịch; khoảng có nhiều nhất bắt đầu ở giờ tương đối {int(np.argmax(hours))}. Đây không phải giờ địa phương đã xác nhận.",
        "correlation": f"Cặp V{first+1} và V{second+1} có |Pearson r| lớn nhất giữa các V trên train: {vn(pairs[first,second])}. Tập con theo thời gian không nhất thiết giữ tương quan bằng 0 của PCA trên nguồn đầy đủ.",
        "fisher": "Hai biến mạnh và một biến yếu theo Fisher trên train: "+"; ".join(f"{row.feature}={vn(row.Fisher)}" for row in selected.itertuples())+". Các V đã ẩn danh nên điểm Fisher không đủ xác nhận hành vi nghiệp vụ gốc.",
        "loadings": "; ".join(component_notes)+". Dấu thành phần là quy ước; độ lớn cho biết đóng góp tương đối sau chuẩn hóa."
    }, "B1.3 B6.1 B6.3", "Computed quantitative observations for the four EDA figures, Fisher and two PCA components", "reporting.diagnostics.supplemental_evidence")
    gradient_failure_demo(cfg, out)
    # Curvature at zero: a local diagnosis, not a global convergence proof.
    curvature = []
    for label, values in [("original_units", raw), ("zscore_train_only", scaled)]:
        extended = np.c_[values, np.ones(len(values))]
        H = extended.T@((0.25*balanced_weights(labels))[:, None]*extended)/len(labels)
        H += np.diag(np.r_[np.full(values.shape[1], cfg.l2), 0])
        eigenvalues = np.linalg.eigvalsh(H)
        curvature.append({"representation": label, "lambda_min_H_at_zero": eigenvalues.min(), "lambda_max_H_at_zero": eigenvalues.max(),
                          "condition_number_at_zero": eigenvalues.max()/max(eigenvalues.min(), 1e-15), "local_quadratic_eta_upper": 2/eigenvalues.max()})
    out.table("Bang_4_6_curvature", curvature, "B3.3", "Hessian condition numbers at zero explain scaling sensitivity; local quadratic step bound is not a global guarantee", "reporting.diagnostics.supplemental_evidence")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    z = np.linspace(-7, 7, 400)
    for name, value, derivative in [("sigmoid", sigmoid(z), sigmoid(z)*(1-sigmoid(z))), ("tanh", np.tanh(z), 1-np.tanh(z)**2), ("ReLU", np.maximum(z, 0), (z > 0).astype(float))]:
        axes[0].plot(z, value, label=name)
        axes[1].plot(z, derivative, label=name)
    axes[0].set(xlabel="Preactivation z", ylabel="Activation", title="Activation functions")
    axes[1].set(xlabel="Preactivation z", ylabel="Derivative away from kinks", title="Saturation and gradients")
    axes[0].legend(); axes[1].legend()
    out.figure("Hinh_2_1_activation_derivatives", fig, "B2 B5.3 slide3a.11-14", "Mathematical curves, independent of experimental model performance", "reporting.diagnostics.supplemental_evidence")
    rows = []
    for activation, init in [("sigmoid", "xavier"), ("relu", "he")]:
        model = MLP(hidden=(64,)*10, activation=activation, init=init, seed=cfg.seed, l2=0).initialize(scaled.shape[1])
        _, dw, _ = model.loss_grad(scaled[:128], labels[:128])
        a, zcache = model.forward(scaled[:128])
        for layer, gradient in enumerate(dw):
            rows.append({"case": f"{activation}+{init}", "layer": layer+1, "gradient_norm": np.linalg.norm(gradient),
                         "activation_std": a[layer+1].std(), "fraction_saturated_or_inactive": np.mean((abs(zcache[layer]) > 4) if activation == "sigmoid" else (zcache[layer] <= 0))})
    out.table("Bang_5_7_vanishing_gradient", rows, "B5.3 slide3b.25 slide3b.40", "Ten-layer initialisation diagnostic, no L2; output layer remains sigmoid for both cases", "reporting.diagnostics.supplemental_evidence")
    fig, ax = plt.subplots(figsize=(7, 4))
    frame = pd.DataFrame(rows)
    for case, part in frame.groupby("case"):
        ax.plot(part.layer, np.maximum(part.gradient_norm, 1e-16), "o-", label=case)
    ax.set(xlabel="Layer (input-side hidden layer = 1)", ylabel="Weight-gradient Frobenius norm", yscale="log", title="Deep-network gradient propagation at initialisation")
    ax.legend()
    out.figure("Hinh_5_4_vanishing_gradient", fig, "B5.3 slide3b.25 slide3b.40", "Controlled architecture diagnostic on the same training rows; interpretation must follow measured gradients", "reporting.diagnostics.supplemental_evidence")
    # Additional useful report figures drawn from stored, actual validation data.
    rank = pd.read_csv(out.tables / "Bang_3_2_fisher_ranking.csv").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(rank.feature, rank.Fisher, color="#2171b5")
    ax.set(xlabel="Training Fisher score", title="Top 15 original and engineered features")
    out.figure("Hinh_3_2_fisher_ranking", fig, "B6.1 slide4.12", "Feature names/ranking from group data, not copied numerical values from lecture examples", "reporting.diagnostics.supplemental_evidence")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    amount = train.Amount.to_numpy()
    for c, colour in [(0, "#2171b5"), (1, "#d95f0e")]:
        axes[0].hist(amount[y == c], bins=60, histtype="step", density=True, color=colour, label=str(c))
        axes[1].hist(np.log1p(amount[y == c]), bins=60, histtype="step", density=True, color=colour, label=str(c))
    axes[0].set(xlabel="Amount (dataset monetary unit)", ylabel="Density", title="Raw amount; tail retained")
    axes[1].set(xlabel="ln(1 + Amount)", ylabel="Density", title="Log transform")
    axes[0].legend(title="Class"); axes[1].legend(title="Class")
    out.figure("Hinh_3_3_amount_before_after", fig, "B6.2 slide4.39-40", f"Measured training skewness: raw={pd.Series(amount).skew():.4f}, log1p={pd.Series(np.log1p(amount)).skew():.4f}", "reporting.diagnostics.supplemental_evidence")
    ablation = pd.read_csv(out.tables / "Bang_5_1_mlp_ablation.csv")
    comparison=pd.read_csv(out.tables/"Bang_3_7_feature_model_comparison.csv")
    confidence=pd.read_csv(out.tables/"Bang_3_8_feature_AP_confidence.csv")
    comparison["key"]=comparison.model+"_"+comparison.variant
    comparison=comparison.merge(confidence[["model","CI_low","CI_high"]].rename(columns={"model":"key"}),on="key",validate="one_to_one").drop(columns="key")
    out.table("Bang_3_9_feature_comparison_CI",comparison,"B6.5","Validation AP and 95% intervals for both models on every feature representation","reporting.diagnostics.supplemental_evidence")
    reference = float(ablation.loc[ablation.experiment == "baseline", "val_AP"].iloc[0])
    ablation["delta_AP_vs_baseline"] = ablation.val_AP-reference
    ablation["observed_result"] = np.where(ablation.delta_AP_vs_baseline < -0.005, "lower validation AP than baseline", np.where(ablation.delta_AP_vs_baseline > 0.005, "higher validation AP than baseline", "similar within 0.005; not a significance test"))
    out.table("Bang_5_8_successful_and_unsuccessful_trials", ablation, "B5.3 B5.4", "Report unsuccessful trials as observed, without preassigning outcomes to zero init or regularisation", "reporting.diagnostics.supplemental_evidence")
    history = pd.read_csv(out.tables / "Bang_4_2_optimizer_histories.csv")
    trials = []
    for name, part in history.groupby("experiment", sort=False):
        loss = part.loss.to_numpy()
        trials.append({"trial": name, "initial_logged_loss": loss[0], "final_loss": loss[-1], "max_loss": np.max(loss),
                       "loss_increases": int(np.sum(np.diff(loss) > 1e-8)), "logged_epochs": len(loss),
                       "observed_status": "loss worsened / unstable" if loss[-1] > loss[0] else "loss decreased; inspect oscillations",
                       "next_action": "compare with train-only zscore and smaller learning rate" if loss[-1] > loss[0] else "compare validation AP before accepting"})
    out.table("Bang_4_7_failed_trial_log", trials, "B3.3 slide1practice.45-47", "Observed optimization failures and successful alternatives; no fictional chronology", "reporting.diagnostics.supplemental_evidence")
    out.json("development_issue_log", [
        {"issue": "Finite-difference test evaluated ReLU at a nondifferentiable zero", "observed_relative_error": 0.29251819238584537,
         "cause": "All-zero preceding activations with zero bias create an exact ReLU kink", "correction": "Use nonzero diagnostic biases away from kinks; retain normal zero bias for actual training", "type": "observed development test-design error", "verification": "tests/test_core.py: test_mlp_every_parameter_two_architectures_and_activations"},
        {"issue": "Full constraint matrix LP exceeded solver memory", "observed_error": "MemoryError: std::bad_alloc", "cause": "Full-set solver allocation on CPU laptop",
         "correction": "Constraint generation: infeasible subset certifies global infeasibility, or check every original margin before certifying separability", "type": "observed development resource failure", "verification": "linear_separability.json and test_lp_separable_and_xor_infeasible"},
        {"issue": "HiGHS presolve returned unknown status instead of a usable certificate", "observed_status":4,"observed_solver_message":"HiGHS Status 15: model_status is Unknown; primal_status is Infeasible",
         "type":"observed solver diagnostic failure","correction":"If highs-ds returns status 4, retry equivalent positively row-scaled inequalities with highs-ipm; preserve both solver messages", "verification":"linear_separability.json: status=2 is required before claiming infeasibility"},
        {"issue": "Deliberately omit activation derivative from BP2", "type": "controlled teaching fault, not historical student error", "verification": "Bang_5_6_BP2_error_before_after.csv", "correction": "Restore Hadamard multiplication by phi prime"}
    ], "B5 B10", "Distinguish real development issues from deliberately induced instructional failures", "reporting.diagnostics.supplemental_evidence")
    additional_result_figures(result, cfg, out, split)


def additional_result_figures(result, cfg, out, split=None):
    result = Path(result)
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(10,6))
    ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis("off")
    boxes=[(0.3,4.6,2.1,0.9,"Original ULB\nsource hash / deduplicate","#e5eef6"),
           (3.1,4.6,2.2,0.9,"Stable Time order\n60 / 20 / 20","#e5eef6"),
           (0.3,2.6,2.1,1.1,"TRAIN\nfit transforms\nfit model weights","#d8f0e4"),
           (3.1,2.6,2.2,1.1,"VALIDATION\nchoose settings\nchoose thresholds","#fff0ce"),
           (6.4,2.6,2.5,1.1,"FREEZE\nsettings + weights\nsource / data hashes","#eee3f7"),
           (6.4,.5,2.5,1.1,"TEST\nfinal scores / CI\nno reselection","#f9dcd5")]
    for x,y,w,h,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08",facecolor=color,edgecolor="#52677c"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=12)
    for start,end in [((2.45,5.05),(3.05,5.05)),((3.7,4.5),(1.3,3.8)),((4.2,4.5),(4.2,3.8)),((2.5,3.15),(3,3.15)),((5.4,3.15),(6.3,3.15)),((7.65,2.5),(7.65,1.7))]:
        ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","lw":1.5,"color":"#52677c"})
    ax.text(.3,.75,"Test data is never used to choose\nfeatures, hyperparameters or thresholds.",fontsize=12,color="#9d2d18")
    out.figure("Hinh_1_5_pipeline",fig,"B1.4 B2 slide4.24-31","Train/validation/test roles and the frozen decision boundary before test evaluation","reporting.diagnostics.additional_result_figures")
    state_path = result/"trained_state.joblib"
    if state_path.exists():
        import joblib
        from matplotlib.patches import Circle
        state = joblib.load(state_path)
        variant, net = state["models"]["MLP"]
        sizes = [net.weights_[0].shape[0]]+[w.shape[1] for w in net.weights_]
        fig, ax = plt.subplots(figsize=(10, 5))
        positions=[]
        for layer,size in enumerate(sizes):
            count=min(size,5)
            yy=np.linspace(-1.3,1.3,count) if count>1 else [0]
            positions.append([(layer,float(y)) for y in yy])
        for first,second in zip(positions[:-1],positions[1:]):
            for x1,y1 in first:
                for x2,y2 in second:
                    ax.plot([x1,x2],[y1,y2],color="#c6d7e5",linewidth=0.7,zorder=0)
        for layer,(nodes,size) in enumerate(zip(positions,sizes)):
            for x,y in nodes:
                ax.add_patch(Circle((x,y),0.11,facecolor="#2171b5" if layer<len(sizes)-1 else "#d95f0e",edgecolor="white"))
            ax.text(layer,1.75,f"{size} units",ha="center",fontweight="bold")
            if size>5:
                ax.text(layer,-1.65,"representative nodes",ha="center",fontsize=8)
        ax.set_xlim(-0.6,len(sizes)-0.4);ax.set_ylim(-2,2.15);ax.axis("off")
        ax.set_title(f"Selected MLP: {' - '.join(map(str,sizes))}; representation={variant}")
        out.figure("Hinh_5_5_network_architecture",fig,"B5.1 slide3a.27-29","Actual selected architecture; diagram omits repeated nodes for readability","reporting.diagnostics.additional_result_figures")
        out.table("Bang_5_9_weight_shapes",[{"layer":i+1,"W_code_shape":str(w.shape),"W_slide_shape":str(w.T.shape),"bias_shape":str(b.shape),"parameters":w.size+b.size} for i,(w,b) in enumerate(zip(net.weights_,net.biases_))],"B5.1","Matrix-shape bridge between row-neuron lecture convention and column-neuron code storage","reporting.diagnostics.additional_result_figures")
        errors_path=out.tables/"Bang_6_10_error_audit.csv"
        if errors_path.exists() and split is not None:
            errors=pd.read_csv(errors_path,float_precision="round_trip")
            builder=state["transforms"]["builder"]
            vcols=[f"V{i}" for i in range(1,29)]
            normal=split.train.loc[split.train.Class==0,vcols].to_numpy()-builder.normal_mean_
            distances=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",normal,builder.normal_precision_,normal),0))
            q95,q99=np.quantile(distances,[.95,.99])
            frame=split.test.set_index("source_row").loc[errors.source_row].reset_index()
            # Causal density needs the actual transaction stream, not just the
            # ten selected errors (which would incorrectly discard context).
            past=np.r_[split.train.Time.to_numpy(),split.validation.Time.to_numpy()]
            full_derived=builder.transform(split.test,past)
            positions=split.test.reset_index(drop=True).reset_index().set_index("source_row").loc[errors.source_row,"index"].to_numpy()
            derived=full_derived[positions]
            z=state["transforms"]["augmented_scaler"].transform(derived)
            groups=[]
            for i,row in errors.iterrows():
                distance=derived[i,-2]
                if row["error"]=="FN" and distance<=q95:
                    group="FN gần phân bố hợp lệ"
                elif row["error"]=="FN" and row["score"]>=state["thresholds"]["MLP"]["F1"]:
                    group="FN do ngưỡng chi phí cao hơn F1"
                elif row["error"]=="FP" and distance>q99:
                    group="FP ở đuôi phân bố hợp lệ"
                else:
                    group="Chồng lấn điểm số; cần kiểm tra thêm"
                groups.append(group)
            errors["hypothesis_group"]=groups
            errors["distance_normal_train"]=derived[:,-2]
            errors["normal_train_q95"]=q95
            errors["normal_train_q99"]=q99
            errors["top_abs_standardized_features"]=["; ".join(f"{builder.names[j]}={z[i,j]:.3f}" for j in np.argsort(-abs(z[i]))[:3]) for i in range(len(errors))]
            out.table("Bang_6_10_error_audit",errors,"B9.2","Ten actual errors with training-only distance evidence and explicitly tentative error hypotheses; no causal claims from anonymous features","reporting.diagnostics.additional_result_figures")
    cost_path=out.tables/"Bang_6_7_test_cost_policies.csv"
    if cost_path.exists():
        cost=pd.read_csv(cost_path)
        compact=[]
        for (model,c),part in cost.groupby(["model","c"],sort=False):
            policies=part.set_index("policy")
            compact.append({"model":model,"c":c,"tau_cost":policies.loc["Cost_validation","threshold"],
                            "cost_at_0.5":policies.loc["0.5","cost"],"cost_at_F1":policies.loc["F1_validation","cost"],
                            "cost_at_cost_threshold":policies.loc["Cost_validation","cost"]})
        out.table("Bang_6_11_cost_policy_compact",compact,"R2","All c values and both models; test cost at each frozen policy in a compact report table","reporting.diagnostics.additional_result_figures")
        row=cost.loc[(cost.model=="MLP")&(cost.c==5)&(cost.policy=="Cost_validation")].iloc[0]
        matrix=np.array([[row.TN,row.FP],[row.FN,row.TP]],dtype=float)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,values,title in [(axes[0],matrix,"Counts"),(axes[1],matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1),"Within-true-class fractions")]:
            image=ax.imshow(values,cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,f"{int(values[i,j]):,}" if ax is axes[0] else f"{values[i,j]:.3f}",ha="center",va="center",color="white" if values[i,j]>.6*values.max() else "black")
            ax.set_xticks([0,1],["Legitimate","Fraud"]);ax.set_yticks([0,1],["Legitimate","Fraud"])
            ax.set(xlabel="Predicted",ylabel="True",title=title)
        out.figure("Hinh_6_7_confusion_matrix",fig,"B9.2 slide3b.61,63","MLP at validation-minimum-cost threshold for c=5; no test threshold optimisation","reporting.diagnostics.additional_result_figures")
    predictions_path=out.tables/"test_predictions.csv"
    if predictions_path.exists():
        from sklearn.metrics import average_precision_score,precision_recall_curve,roc_curve
        prediction=pd.read_csv(predictions_path,float_precision="round_trip")
        names=[name for name in ["Logistic_original","Logistic","PLA","Pocket","MLP","PCA_T2","PCA_SPE"] if name in prediction]
        y=prediction.Class.to_numpy()
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for name in names:
            p,r,_=precision_recall_curve(y,prediction[name]);fpr,tpr,_=roc_curve(y,prediction[name])
            axes[0].plot(r,p,label=f"{name}: AP={average_precision_score(y,prediction[name]):.3f}")
            axes[1].plot(fpr,tpr,label=name)
        axes[0].set(xlabel="Recall",ylabel="Precision",title="Main model families: PR")
        axes[1].set(xlabel="False positive rate",ylabel="True positive rate",title="Main model families: ROC")
        axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
        out.figure("Hinh_6_8_PR_ROC_main",fig,"R1","Readable main-family curves; Hinh_6_4_PR_ROC contains every predeclared model","reporting.diagnostics.additional_result_figures")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        supplemental_evidence(prepare_data(root/"data"/"creditcard.csv"), Config(args.group), args.result or root/"results"/f"N{args.group:02d}")
