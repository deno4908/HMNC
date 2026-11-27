from __future__ import annotations

import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_curve
from sklearn.neural_network import MLPClassifier

from .artifacts import Artifacts
from .common import balanced_weights, stratified_subset
from .data_prep import FEATURES, data_dictionary
from .evaluate import (bootstrap_ap, correct_undersampling, cost_curve, ranking_metrics,
                       select_cost_threshold, select_f1_threshold, threshold_metrics)
from .features import FeatureBuilder, FisherLDA, PCA, ZScore, feature_dictionary, filtered_indices, fisher_scores
from .hand_calc import hand_reference
from .mlp import MLP, stratified_batches
from .optim_linear import LogisticGD, gradient_check, logistic_loss_grad
from .perceptron import Perceptron, separability_lp


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def eda(split, out):
    train = split.train
    out.json("data_audit", split.audit, "B1.2 B1.4", "Source integrity, duplicates and temporal split", "src.data_prep.prepare_data")
    out.table("Bang_1_1_split_counts", split.audit["splits"], "B1.4", "Temporal 60/20/20 split after duplicate removal")
    out.table("Bang_1_2_data_dictionary", data_dictionary(), "B1.2", "Data dictionary for every original variable", "src.data_prep.data_dictionary")
    out.table("Bang_1_3_train_descriptive", train[FEATURES].describe().T.reset_index(names="feature"), "B1.3", "Training-set descriptive statistics")
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = train.Class.value_counts().sort_index()
    ax.bar(["Legitimate", "Fraud"], counts, color=["#2c7fb8", "#d95f0e"])
    ax.set(yscale="log", ylabel="Number of training transactions (log scale)", title="Training label imbalance")
    for i, value in enumerate(counts):
        ax.text(i, value, f"{value:,}", ha="center", va="bottom")
    out.figure("Hinh_1_1_labels", fig, "B1.3", f"Training fraud prevalence = {train.Class.mean():.6%}; majority-class accuracy = {1-train.Class.mean():.6%}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([np.log1p(train.loc[train.Class == c, "Amount"]) for c in (0, 1)], tick_labels=["Legitimate", "Fraud"], showfliers=False)
    ax.set(ylabel="ln(1 + Amount / dataset monetary unit)", title="Amount distribution by class")
    medians = train.groupby("Class").Amount.median().to_dict()
    out.figure("Hinh_1_2_amount", fig, "B1.3", f"Training median Amount by class: {medians}; large amounts retained")
    fig, ax = plt.subplots(figsize=(8, 4))
    hours = np.arange(49)
    counts, _ = np.histogram(train.Time / 3600, bins=hours)
    ax.bar(hours[:-1], counts, width=0.95)
    ax.set(xlabel="Hours since first transaction (not verified wall clock)", ylabel="Transactions per one-hour bin", title="Training transaction density")
    active = counts[counts > 0]
    out.figure("Hinh_1_3_time_density", fig, "B1.3 B6.2", f"Nonempty hourly bins range {active.min()}..{active.max()}; midnight is an assumption, not known metadata")
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = train[FEATURES].corr()
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set_title("Training feature correlation")
    vc = train[[f"V{i}" for i in range(1, 29)]]
    vcorr = vc.corr().to_numpy()
    offdiag = vcorr[~np.eye(28, dtype=bool)]
    out.figure("Hinh_1_4_correlation", fig, "B1.3 B6.1", f"V-components max absolute off-diagonal correlation = {np.max(abs(offdiag)):.6f} on temporal training subset")
    out.table("Bang_3_1_V_component_checks", [{"feature": col, "train_mean": vc[col].mean(), "train_variance": vc[col].var()} for col in vc], "B6.1", "Check empirical PCA-component means and variances; no assumption that a temporal subset preserves full-data PCA properties")


def linear_model(cfg, seed=None, **kwargs):
    params = dict(optimizer="momentum", learning_rate=0.05, epochs=cfg.epochs * 2,
                  batch_size=cfg.batch_size, momentum=0.9, l2=cfg.l2,
                  seed=cfg.seed if seed is None else seed, patience=cfg.patience)
    params.update(kwargs)
    return LogisticGD(**params)


def network(cfg, settings=None, seed=None, **kwargs):
    params = dict(hidden=(32,), activation="relu", init="he", learning_rate=0.01,
                  optimizer="momentum", momentum=0.9, l2=cfg.l2, epochs=cfg.epochs,
                  batch_size=cfg.batch_size, patience=cfg.patience, seed=cfg.seed if seed is None else seed)
    params.update(settings or {})
    params.update(kwargs)
    return MLP(**params)


def optimizer_experiments(X, raw_X, y, cfg, out):
    rows, histories = [], []
    weights = balanced_weights(y)
    for optimizer in ("gd", "sgd", "mini_batch", "momentum"):
        started = time.perf_counter()
        epochs = min(cfg.epochs, 10) if optimizer == "sgd" else cfg.epochs * 2
        size=len(y) if optimizer in ("gd","momentum") else cfg.batch_size
        model = linear_model(cfg, optimizer=optimizer, learning_rate=0.05, epochs=epochs, patience=0,batch_size=size).fit(X, y, weights)
        rows.append({"experiment": "optimizer", "optimizer": optimizer, "learning_rate": 0.05, "normalized": True, "updates": model.history_[-1]["updates"], "final_loss": model.history_[-1]["loss"], "seconds":time.perf_counter()-started, "epoch_loss_increment_std":float(np.std(np.diff([r["loss"] for r in model.history_])))})
        histories.extend([{**row, "experiment": optimizer} for row in model.history_])
    fig, ax = plt.subplots(figsize=(7, 4))
    for optimizer in ("gd", "sgd", "mini_batch", "momentum"):
        h = pd.DataFrame([r for r in histories if r["experiment"] == optimizer])
        ax.plot(h.updates, h.loss, label=optimizer)
    ax.set(xlabel="Parameter updates", ylabel="Weighted BCE + L2", title="Optimizers: equal zero initialisation and learning rate")
    ax.legend()
    out.figure("Hinh_4_1_optimizers", fig, "B3.1 B3.2", "Same training subset, objective, zero initialisation and eta=0.05; GD and momentum both use full-batch gradients to isolate momentum; epoch-end loss against actual updates")
    target = max(rows[0]["final_loss"], rows[-1]["final_loss"]) + 0.01
    for row in rows:
        crossed = [r["updates"] for r in histories if r["experiment"] == row["optimizer"] and r["loss"] <= target]
        row.update(target_loss=target, updates_to_target=min(crossed) if crossed else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for normalized, values, ax in [(False, raw_X, axes[0]), (True, X, axes[1])]:
        for eta in (0.001, 0.01, 0.1, 1.0):
            model = linear_model(cfg, optimizer="gd", learning_rate=eta, epochs=cfg.epochs*2, patience=0).fit(values, y, weights)
            label = f"zscore={normalized}, eta={eta}"
            histories.extend([{**r, "experiment": label} for r in model.history_])
            loss = np.array([r["loss"] for r in model.history_])
            ax.plot(np.arange(1, len(loss)+1), np.minimum(loss, 1e6), label=str(eta))
            rows.append({"experiment": "learning_rate", "optimizer": "gd", "learning_rate": eta, "normalized": normalized,
                         "updates": model.history_[-1]["updates"], "final_loss": loss[-1], "loss_increased": bool(loss[-1] > loss[0]), "max_loss": loss.max()})
        ax.set(xlabel="Epoch / batch-GD update", ylabel="Weighted BCE + L2", yscale="log", title="Z-score" if normalized else "Original units")
        ax.legend(title="Learning rate")
    out.figure("Hinh_4_2_learning_rates", fig, "B3.3", "Four logarithmic learning rates with and without standardisation; values above 1e6 visually clipped")
    out.table("Bang_4_1_optimizer_summary", rows, "B3.1 B3.2 B3.3", "Optimizer and learning-rate comparison; failed target crossings remain empty")
    out.table("Bang_4_2_optimizer_histories", histories, "B3", "Reproducible loss/update histories")


def feature_variants(train, validation, cfg, out):
    log("B6: fit feature transforms on train only")
    y, vy = train.Class.to_numpy(), validation.Class.to_numpy()
    builder = FeatureBuilder().fit(train)
    raw = builder.transform(train)
    vraw = builder.transform(validation, train.Time.to_numpy())
    original_scaler = ZScore().fit(raw[:, :30])
    augmented_scaler = ZScore().fit(raw)
    original, vorig = original_scaler.transform(raw[:, :30]), original_scaler.transform(vraw[:, :30])
    augmented, vaug = augmented_scaler.transform(raw), augmented_scaler.transform(vraw)
    scores = fisher_scores(augmented, y)
    out.table("Bang_3_2_fisher_ranking", pd.DataFrame({"feature": builder.names, "Fisher": scores}).sort_values("Fisher", ascending=False), "B6.1", "Training-only Fisher feature ranking")
    out.table("Bang_3_3_new_features", feature_dictionary(scores), "B6.2", "Six causal or training-fitted new features, formulas, meanings and Fisher scores")
    aux = stratified_subset(y, cfg.aux_size, cfg.rng(101))
    pca = PCA().fit(augmented)
    reference = ReferencePCA(svd_solver="full").fit(augmented)
    eigen_error = float(np.max(abs(pca.eigenvalues_-reference.explained_variance_)))
    if eigen_error > 1e-6:
        raise AssertionError(f"PCA eigenvalue mismatch {eigen_error}")
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k95 = int(np.searchsorted(cumulative, 0.95) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(1, len(cumulative)+1), pca.explained_variance_ratio_, alpha=0.5, label="Individual")
    ax.plot(np.arange(1, len(cumulative)+1), cumulative, "o-", markersize=3, label="Cumulative")
    ax.axhline(0.95, color="gray", linestyle="--")
    ax.set(xlabel="Principal component", ylabel="Explained variance fraction", title="PCA of standardised augmented training features")
    ax.legend()
    out.figure("Hinh_3_1_pca_variance", fig, "B6.3", f"95% cumulative variance needs k={k95}; sklearn eigenvalue max error={eigen_error:.3g}")
    out.table("Bang_3_4_pca_loadings", pd.DataFrame({"feature": builder.names, "PC1_loading": pca.components_[0], "PC2_loading": pca.components_[1]}), "B6.3", "First two PCA loadings; original V-feature semantics are anonymised")
    selection_rows, options = [], []
    for k in sorted({min(5, augmented.shape[1]), min(10, augmented.shape[1]), min(20, augmented.shape[1]), k95}):
        tr, va = pca.transform(augmented, k), pca.transform(vaug, k)
        model = linear_model(cfg).fit(tr[aux], y[aux], balanced_weights(y[aux]), (va, vy))
        ap = average_precision_score(vy, model.predict_proba(va))
        selection_rows.append({"method": "PCA", "size": k, "val_AP": ap})
        options.append((ap, k))
    _, k = max(options, key=lambda item: item[0])
    choices = []
    for count in (5, 10, 20):
        indices = filtered_indices(augmented, y, count)
        model = linear_model(cfg).fit(augmented[aux][:, indices], y[aux], balanced_weights(y[aux]), (vaug[:, indices], vy))
        ap = average_precision_score(vy, model.predict_proba(vaug[:, indices]))
        selection_rows.append({"method": "Fisher+correlation", "size": len(indices), "val_AP": ap})
        choices.append((ap, indices, "Fisher+correlation"))
    embedded = LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1, class_weight="balanced", random_state=cfg.seed, max_iter=1000).fit(augmented[aux], y[aux])
    embedded_indices = np.flatnonzero(abs(embedded.coef_[0]) > 1e-8)
    if len(embedded_indices):
        model = linear_model(cfg).fit(augmented[aux][:, embedded_indices], y[aux], balanced_weights(y[aux]), (vaug[:, embedded_indices], vy))
        ap = average_precision_score(vy, model.predict_proba(vaug[:, embedded_indices]))
        selection_rows.append({"method": "L1 embedded", "size": len(embedded_indices), "val_AP": ap})
        choices.append((ap, embedded_indices, "L1 embedded"))
    _, selected, method = max(choices, key=lambda item: item[0])
    lda = FisherLDA().fit(augmented, y)
    lda_scaler = ZScore().fit(lda.transform(augmented))
    variants = {"original": (original, vorig), "augmented": (augmented, vaug), "pca": (pca.transform(augmented, k), pca.transform(vaug, k)),
                "selected": (augmented[:, selected], vaug[:, selected]), "lda": (lda_scaler.transform(lda.transform(augmented)), lda_scaler.transform(lda.transform(vaug)))}
    out.table("Bang_3_5_feature_selection", selection_rows, "B6.3 B6.4", "Validation comparison of PCA dimensions and two feature-selection families")
    out.table("Bang_3_6_selected_features", [{"method": method, "feature": builder.names[i], "index": i, "Fisher": scores[i]} for i in selected], "B6.4", "Frozen list of retained features")
    out.json("feature_checks", {"pca_eigen_max_abs_error": eigen_error, "pca_k95": k95, "pca_selected_k": k,
                                "pca_reconstruction_MSE": float(np.mean((augmented-pca.inverse_transform(pca.transform(augmented, k)))**2)),
                                "selected_family": method, "selected_indices": selected, "lda_SW": lda.sw_, "lda_SB": lda.sb_, "lda_direction": lda.direction_}, "B6", "PCA/LDA checks and train-fitted feature-selection state")
    transforms = dict(builder=builder, original_scaler=original_scaler, augmented_scaler=augmented_scaler,
                      pca=pca, pca_k=k, selected=selected, lda=lda, lda_scaler=lda_scaler)
    return variants, transforms, aux, raw


def transform_test(transforms, test, past_times):
    raw = transforms["builder"].transform(test, past_times)
    augmented = transforms["augmented_scaler"].transform(raw)
    return {"original": transforms["original_scaler"].transform(raw[:, :30]), "augmented": augmented,
            "pca": transforms["pca"].transform(augmented, transforms["pca_k"]), "selected": augmented[:, transforms["selected"]],
            "lda": transforms["lda_scaler"].transform(transforms["lda"].transform(augmented))}


def mlp_settings_experiments(X, y, vx, vy, cfg, out):
    baseline = dict(hidden=(32,), activation="relu", init="he", optimizer="momentum", l2=cfg.l2)
    settings = [("baseline", baseline)]
    settings += [("width_64", {**baseline, "hidden": (64,)}), ("depth_64_32", {**baseline, "hidden": (64, 32)}),
                 ("sigmoid_xavier", {**baseline, "activation": "sigmoid", "init": "xavier"}),
                 ("deep_sigmoid", {**baseline, "hidden": (64, 32), "activation": "sigmoid", "init": "xavier"}),
                 ("zero_init", {**baseline, "init": "zero"}), ("constant_init", {**baseline, "init": "constant"}),
                 ("xavier_init", {**baseline, "init": "xavier"}), ("sgd", {**baseline, "optimizer": "sgd"}),
                 ("no_l2", {**baseline, "l2": 0.0}), ("l2_0.001", {**baseline, "l2": 0.001}),
                 ("no_early_stop", {**baseline, "patience": 0})]
    rows, models, history_rows = [], [], []
    for name, params in settings:
        log(f"B5 auxiliary: {name}")
        net = network(cfg, params, epochs=min(cfg.epochs, 25)).fit(X, y, balanced_weights(y), (vx, vy))
        ap = float(average_precision_score(vy, net.predict_proba(vx)))
        rows.append({"experiment": name, "hidden": str(params["hidden"]), "activation": params["activation"], "init": params["init"],
                     "optimizer": params["optimizer"], "l2": params["l2"], "early_stopping": params.get("patience", cfg.patience) > 0, "epochs": len(net.history_), "val_AP": ap})
        models.append((ap, params, net))
        history_rows.extend([{**row,"experiment":name} for row in net.history_])
    out.table("Bang_5_1_mlp_ablation", rows, "B5.3 B5.4", "One-factor MLP ablations on the same training subset; deep sigmoid is an additional saturation diagnostic")
    out.table("Bang_5_10_all_ablation_histories", history_rows, "B5.3 B5.4", "All successful and unsuccessful trial learning curves; do not discard bad configurations")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, (_, _, net) in zip([n for n, _ in settings], models):
        axes[0].plot([r["epoch"] for r in net.history_], [r["loss"] for r in net.history_], label=label)
        axes[1].plot([r["epoch"] for r in net.history_], [r["val_ap"] for r in net.history_], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE + L2", title="Auxiliary training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation AP", title="Auxiliary validation AP")
    axes[1].legend(fontsize=6)
    out.figure("Hinh_5_1_mlp_ablation", fig, "B5.3 B5.4", "Compare depth, activation, symmetry from constant initialisation, optimiser and regularisation")
    # Tune architecture/activation/optimiser, but require valid early stopping for main fits.
    best = max((item for item in models if item[1].get("patience", cfg.patience) != 0), key=lambda item: item[0])
    return best[1]


def perceptron_experiments(X, raw, y, vx, vy, cfg, out):
    rows, histories = [], []
    for normalized, values, valid in [(False, raw, vx * 0), (True, X, vx)]:
        # Raw validation is not used in this ablation; record training mistakes.
        for repeat in range(cfg.repeats):
            seed = cfg.child_seed(2000+repeat)
            model = Perceptron(epochs=min(cfg.epochs, 20), seed=seed, pocket=True).fit(values, y)
            rows.append({"normalised": normalized, "repeat": repeat, "seed": seed, "last_errors": model.history_[-1]["errors"], "pocket_errors": model.history_[-1]["pocket_errors"], "updates": model.history_[-1]["updates"]})
            histories.extend([{**r, "normalised": normalized, "repeat": repeat} for r in model.history_])
    a = Perceptron(epochs=min(cfg.epochs, 20), seed=cfg.seed, learning_rate=1).fit(X, y)
    b = Perceptron(epochs=min(cfg.epochs, 20), seed=cfg.seed, learning_rate=0.1).fit(X, y)
    invariant = {"eta_a": 1, "eta_b": 0.1, "prediction_disagreements": int(np.sum(np.sign(a.decision_function(X)) != np.sign(b.decision_function(X)))),
                 "max_parameter_scaling_error": float(np.max(abs(0.1*a.w_-b.w_))), "initialisation": "zero; identical row order"}
    out.json("pla_eta_invariance", invariant, "B4.3", "Positive learning-rate scaling experiment; floating-point effects are reported rather than concealed")
    frame = out.table("Bang_4_3_pla_repeats", rows, "B4.3", "Five training-order seeds with and without scaling; exact Pocket evaluated after every update as in Chapter 2 slide 25")
    summary = frame.groupby("normalised")[["last_errors", "pocket_errors", "updates"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(str(v) for v in col if str(v)) if isinstance(col, tuple) else col for col in summary.columns]
    out.table("Bang_4_4_pla_mean_std", summary, "B4.3", "Mean and standard deviation over the required repeated PLA/Pocket runs")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, normalized in zip(axes, [False, True]):
        h = pd.DataFrame([r for r in histories if r["normalised"] == normalized])
        means = h.groupby("epoch")[["errors", "pocket_errors"]].mean()
        ax.plot(means.index, means.errors, label="PLA last iterate")
        ax.plot(means.index, means.pocket_errors, label="Pocket best checkpoint")
        ax.set(xlabel="Epoch", ylabel="Training mistakes (ties count as mistakes)", title="Z-score" if normalized else "Original units")
        ax.legend()
    out.figure("Hinh_4_3_pla_pocket", fig, "B4.3", "PLA/Pocket training-error trajectories averaged across seeded training orders")
    out.table("Bang_4_5_pla_histories", histories, "B4.3", "Epoch-by-epoch mistakes and cumulative updates")


def numerical_checks(augmented, y, names, rows, cfg, out):
    reference = hand_reference(augmented, y, names, cfg.seed, rows)
    out.json("Phu_luc_A_computed_reference", reference, "B7.1 B7.2 B7.3", "Computed reference; students must supply and verify their own hand derivations", "src.hand_calc.hand_reference")
    out.table("Bang_A_1_six_samples", [{"train_index": int(idx), "source_row": int(source), "label": int(label), "x1": point[0], "x2": point[1], "feature_1": reference["feature_names"][0], "feature_2": reference["feature_names"][1]} for idx, source, label, point in zip(reference["train_indices"], reference["source_rows"], reference["labels"], reference["samples"])], "B7", "Six mandated samples in alternating positive/negative order", "src.hand_calc.hand_reference")
    out.table("Bang_A_2_pla_updates", reference["pla_steps"], "B7.1", "One complete PLA epoch over the six prescribed samples", "src.hand_calc.hand_reference")
    idx = np.asarray(reference["train_indices"])
    rng = cfg.rng(102)
    check = gradient_check(augmented[idx, :3], y[idx], rng.normal(0, 0.2, 3), 0.1, balanced_weights(y)[idx], l2=cfg.l2)
    out.json("logistic_gradient_check", check, "B3.4", "Float64 central finite differences of weighted BCE plus L2", "src.optim_linear.gradient_check")
    if not check["passed"]:
        raise AssertionError("Logistic gradient check failed")
    checks = []
    for hidden in [(3,), (3, 2)]:
        for activation in ("sigmoid", "relu"):
            net = MLP(hidden=hidden, activation=activation, init="xavier", l2=cfg.l2, seed=cfg.seed).initialize(2)
            if activation == "relu":
                for bias in net.biases_[:-1]:
                    bias[:] = 0.13
            for row in net.gradient_check(reference["samples"], reference["labels"], np.linspace(0.5, 1.5, 6)):
                checks.append({"architecture": str((2,)+hidden+(1,)), "activation": activation, **row})
    out.table("Bang_5_2_gradient_checks", checks, "B5.2", "Every weight and bias checked on two architectures; ReLU test biases avoid non-differentiable zero preactivations", "src.mlp.MLP.gradient_check")
    if not all(row["passed"] for row in checks):
        raise AssertionError("MLP gradient check failed")
    return reference


def library_network(X, y, vx, vy, settings, cfg):
    """External validation stopping; never use sklearn's random validation split."""
    model = MLPClassifier(hidden_layer_sizes=settings["hidden"], activation="logistic" if settings["activation"] == "sigmoid" else settings["activation"],
                          solver="sgd", learning_rate="constant", learning_rate_init=0.01,
                          momentum=0.9 if settings["optimizer"] == "momentum" else 0,
                          nesterovs_momentum=False, early_stopping=False, shuffle=False, random_state=cfg.seed, max_iter=1)
    sw, rng, best_ap, best, stale = balanced_weights(y), cfg.rng(2500), -np.inf, None, 0
    history = []
    for epoch in range(cfg.epochs):
        for idx in stratified_batches(y, cfg.batch_size, rng):
            # sklearn divides alpha by sum(batch weights), so match lambda.
            model.set_params(alpha=settings["l2"] * sw[idx].sum(), batch_size=len(idx))
            model.partial_fit(X[idx], y[idx], classes=np.array([0, 1]), sample_weight=sw[idx])
        ap = float(average_precision_score(vy, model.predict_proba(vx)[:, 1]))
        history.append({"epoch": epoch+1, "val_AP": ap})
        if ap > best_ap + 1e-5:
            best_ap, best, stale = ap, copy.deepcopy(model), 0
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    return best, history


def imbalance_experiment(X, y, vx, vy, cfg, out):
    log("R3: weighted BCE, undersampling and random oversampling")
    rng = cfg.rng(3000)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    retained = rng.choice(neg, max(1, int(0.1*len(neg))), replace=False)
    beta = len(retained)/len(neg)
    under = rng.permutation(np.r_[pos, retained])
    over = rng.permutation(np.r_[neg, rng.choice(pos, len(neg), replace=True)])
    models, predictions = {}, {}
    for name, idx, weighted in [("Weighted_BCE", np.arange(len(y)), True), ("Undersampling", under, False), ("Oversampling", over, False)]:
        model = linear_model(cfg).fit(X[idx], y[idx], balanced_weights(y[idx]) if weighted else None, (vx, vy))
        models[name] = model
        predictions[name] = model.predict_proba(vx)
    predictions["Undersampling_corrected"] = correct_undersampling(predictions["Undersampling"], beta)
    table = [{"method": name, "val_AP": average_precision_score(vy, p), "Brier": brier_score_loss(vy, p), "beta": beta if "Undersampling" in name else np.nan} for name, p in predictions.items()]
    out.table("Bang_6_1_R3_validation", table, "R3", "Same logistic objective family and chronological validation set; resampling only train")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal calibration")
    for name, probability in predictions.items():
        fraction, predicted = calibration_curve(vy, probability, n_bins=10, strategy="quantile")
        ax.plot(predicted, fraction, "o-", markersize=3, label=name)
    ax.set(xlabel="Mean predicted probability (quantile bins)", ylabel="Observed fraud fraction", title="Validation reliability: undersampling correction")
    ax.legend(fontsize=7)
    out.figure("Hinh_6_1_R3_reliability", fig, "R3", f"Analytic undersampling correction with actual retained beta={beta:.8f}; weighted sigmoid scores are not presumed calibrated")
    out.json("resampling_manifest", {"beta_target": 0.1, "beta_actual": beta, "train_original": len(y), "train_undersampled": len(under), "train_oversampled": len(over), "train_fraud": len(pos), "seed": cfg.child_seed(3000)}, "R3", "Training-only random sampling; actual beta used in the analytic formula")
    return models, beta


def anomaly_experiment(train_original_raw, y, validation_original_raw, vy, cfg, out):
    log("R4: PCA fitted only to legitimate training transactions")
    normal_scaler = ZScore().fit(train_original_raw[y == 0])
    normal = normal_scaler.transform(train_original_raw[y == 0])
    validation = normal_scaler.transform(validation_original_raw)
    model = PCA().fit(normal)
    choices, records = {}, []
    for kind in ("T2", "SPE"):
        candidates = []
        for k in (5, 10, 15, 20, 25, 29):
            scores = model.anomaly_scores(validation, k)[0 if kind == "T2" else 1]
            ap = float(average_precision_score(vy, scores))
            threshold = select_f1_threshold(vy, scores)
            records.append({"score": kind, "k": k, "val_AP": ap, "validation_F1_threshold": threshold})
            candidates.append((ap, k, threshold))
        ap, k, threshold = max(candidates, key=lambda item: item[0])
        choices[kind] = {"k": k, "threshold": threshold, "validation_AP": ap}
    out.table("Bang_6_2_R4_pca_validation", records, "R4", "Normal-only PCA dimensionality and thresholds selected exclusively using validation")
    return dict(scaler=normal_scaler, model=model, choices=choices)


def label_budget_experiment(X, y, vx, vy, settings, cfg, out):
    log("R4: 4 label fractions x repeated seeds")
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    models, rows = [], []
    for repeat in range(cfg.repeats):
        rng = cfg.rng(4000+repeat)
        ordered = rng.permutation(positive)
        for fraction in (0.1, 0.25, 0.5, 1.0):
            count = max(1, int(np.ceil(fraction*len(positive))))
            idx = np.sort(np.r_[negative, ordered[:count]])
            # Refit scaling on the retained training subset; unselected positives
            # are neither relabelled negative nor used in supervised statistics.
            scaler = ZScore().fit(X[idx])
            net = network(cfg, settings, seed=cfg.child_seed(4100+repeat)).fit(scaler.transform(X[idx]), y[idx], balanced_weights(y[idx]), (scaler.transform(vx), vy))
            ap = float(average_precision_score(vy, net.predict_proba(scaler.transform(vx))))
            rows.append({"repeat": repeat, "fraction": fraction, "fraud_used": count, "fraud_available": len(positive), "negative_used": len(negative), "seed": cfg.child_seed(4100+repeat), "val_AP": ap})
            models.append({"repeat": repeat, "fraction": fraction, "scaler": scaler, "model": net, "fraud_used": count})
            log(f"R4 labels repeat={repeat+1}/{cfg.repeats}, fraction={fraction:.0%}, validation AP={ap:.4f}")
    out.table("Bang_6_3_R4_labels_validation", rows, "R4", "Every label-budget point repeated with derived seeds; negatives fixed and unrevealed positive rows excluded")
    plot_label_curve(pd.DataFrame(rows), "val_AP", "Validation AP", out, "Hinh_6_2_labels_validation")
    return models


def plot_label_curve(frame, column, ylabel, out, name):
    summary = frame.groupby("fraction")[column].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(summary.fraction*100, summary["mean"], yerr=summary["std"].fillna(0), marker="o", capsize=4)
    ax.set(xlabel="Available training fraud labels (%)", ylabel=ylabel, title="MLP sensitivity to available positive labels")
    ax.set_xticks([10, 25, 50, 100])
    out.figure(name, fig, "R4", "Mean +/- one sample standard deviation across independent derived seeds; same validation/test population")


def decision_regions(X, y, cfg, settings, out):
    columns = np.argsort(-fisher_scores(X, y), kind="stable")[:2]
    points = X[:, columns]
    pla = Perceptron(epochs=min(cfg.epochs, 20), seed=cfg.seed, pocket=True).fit(points, y)
    net = network(cfg, settings).fit(points, y, balanced_weights(y))
    limits = np.quantile(points, [0.01, 0.99], axis=0)
    xx, yy = np.meshgrid(np.linspace(limits[0, 0]-0.2, limits[1, 0]+0.2, 130), np.linspace(limits[0, 1]-0.2, limits[1, 1]+0.2, 130))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, score, title in [(axes[0], pla.decision_function(grid), "Pocket: margin >= 0"), (axes[1], net.predict_proba(grid)-0.5, "MLP: score >= 0.5")]:
        ax.contourf(xx, yy, (score.reshape(xx.shape) >= 0).astype(float), levels=[-0.5, 0.5, 1.5], alpha=0.25, colors=["#3288bd", "#d53e4f"])
        ax.scatter(points[y == 0, 0], points[y == 0, 1], s=2, alpha=0.12, c="#3288bd")
        ax.scatter(points[y == 1, 0], points[y == 1, 1], s=12, c="#d53e4f", label="Fraud")
        ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()), xlabel=f"Standardised feature index {columns[0]}", ylabel=f"Standardised feature index {columns[1]}", title=title)
    out.figure("Hinh_4_4_decision_regions", fig, "B4.4", "Two-dimensional illustrative models trained on the same two highest-Fisher original features; axes cropped to central training range")


def train_validation(split, cfg, out):
    start = time.perf_counter()
    eda(split, out)
    train, validation = split.train, split.validation
    y, vy = train.Class.to_numpy(), validation.Class.to_numpy()
    variants, transforms, aux, raw = feature_variants(train, validation, cfg, out)
    numerical_checks(variants["augmented"][0], y, transforms["builder"].names, train.source_row.to_numpy(), cfg, out)
    log("B3: optimizer and learning-rate experiments")
    optimizer_experiments(variants["original"][0][aux], raw[aux, :30], y[aux], cfg, out)
    log("B4: repeated PLA/Pocket experiments and full-train linear feasibility LP")
    perceptron_experiments(variants["original"][0][aux], raw[aux, :30], y[aux], variants["original"][1], vy, cfg, out)
    lp = separability_lp(variants["original"][0], y, time_limit=90)
    lp["representation"]="30 original features, train-only z-score, with bias"
    out.json("linear_separability", lp, "B4.2", "Full training-set linear feasibility; timeout is inconclusive, not proof of inseparability", "src.perceptron.separability_lp")
    settings = mlp_settings_experiments(variants["original"][0][aux], y[aux], variants["original"][1], vy, cfg, out)
    models, val_predictions, feature_rows = {}, {}, []
    for variant, (X, vx) in variants.items():
        log(f"Main full-train models: {variant}, dimension={X.shape[1]}")
        logistic = linear_model(cfg).fit(X, y, balanced_weights(y), (vx, vy))
        net = network(cfg, settings).fit(X, y, balanced_weights(y), (vx, vy))
        models[f"Logistic_{variant}"] = (variant, logistic)
        models[f"MLP_{variant}"] = (variant, net)
        for label, model in [("Logistic", logistic), ("MLP", net)]:
            key = f"{label}_{variant}"
            val_predictions[key] = model.predict_proba(vx)
            feature_rows.append({"model": label, "variant": variant, "dimension": X.shape[1], "train_n": len(y), **ranking_metrics(vy, val_predictions[key])})
    for label in ("Logistic", "MLP"):
        name = max((name for name in models if name.startswith(label+"_")), key=lambda name: average_precision_score(vy, val_predictions[name]))
        models[label] = models[name]
        val_predictions[label] = val_predictions[name]
    out.table("Bang_3_7_feature_model_comparison", feature_rows, "B6.5", "Same temporal split, full training data and validation AP across five feature representations")
    ci, _ = bootstrap_ap(vy, {k: v for k, v in val_predictions.items() if "_" in k}, cfg.rng(5001), cfg.bootstrap)
    out.table("Bang_3_8_feature_AP_confidence", ci, "B6.5", "Validation AP 95% bootstrap confidence intervals for every representation")
    # Linear library reference has exactly the full-data L2 scaling.
    log("B3/B5: library references")
    X, vx = variants["original"]
    reference_logistic = LogisticRegression(C=1/(cfg.l2*len(y)), solver="lbfgs", max_iter=2000, tol=1e-9, random_state=cfg.seed).fit(X, y, sample_weight=balanced_weights(y))
    models["Logistic_sklearn"] = ("original", reference_logistic)
    val_predictions["Logistic_sklearn"] = reference_logistic.predict_proba(vx)[:, 1]
    difference = float(abs(average_precision_score(vy, val_predictions["Logistic_original"]) - average_precision_score(vy, val_predictions["Logistic_sklearn"])))
    custom = models["Logistic_original"][1]
    custom_loss, custom_dw, custom_db = logistic_loss_grad(X,y,custom.w_,custom.b_,balanced_weights(y),cfg.l2)
    reference_loss, reference_dw, reference_db = logistic_loss_grad(X,y,reference_logistic.coef_[0],reference_logistic.intercept_[0],balanced_weights(y),cfg.l2)
    out.json("logistic_library_comparison", {"absolute_AP_difference": difference, "within_0.005": difference <= 0.005,
                                            "C": 1/(cfg.l2*len(y)), "lambda": cfg.l2, "objective": "mean(weight*BCE)+lambda/2||w||^2",
                                            "custom_validation_AP":average_precision_score(vy,val_predictions["Logistic_original"]),"reference_validation_AP":average_precision_score(vy,val_predictions["Logistic_sklearn"]),
                                            "custom_training_objective":custom_loss,"reference_training_objective":reference_loss,
                                            "custom_gradient_norm":float(np.linalg.norm(np.r_[custom_dw,custom_db])),"reference_gradient_norm":float(np.linalg.norm(np.r_[reference_dw,reference_db])),
                                            "explanation_if_needed": "Custom mini-batch momentum stops by external validation AP; sklearn LBFGS optimises the regularised training objective to a tighter tolerance. Inspect saved convergence curves."}, "B3.4", "Matched full-data weighted objective and unpenalised bias")
    selected_variant = models["MLP"][0]
    X, vx = variants[selected_variant]
    library, library_history = library_network(X, y, vx, vy, settings, cfg)
    models["MLP_sklearn"] = (selected_variant, library)
    val_predictions["MLP_sklearn"] = library.predict_proba(vx)[:, 1]
    out.table("Bang_5_3_library_comparison", [{"model": name, "variant": models[name][0], "val_AP": average_precision_score(vy, val_predictions[name]), "reason_for_difference": "Different random initialisation (custom He/Xavier vs sklearn Glorot); sklearn normalises batch data gradients by sum(weights), custom uses batch size. L2 and external stopping rules aligned."} for name in ("MLP", "MLP_sklearn")], "B5.5", "Same architecture, activation, learning rate and optimizer; implementation differences disclosed")
    out.table("Bang_5_4_library_history", library_history, "B5.5", "Reference MLP external chronological validation stopping history")
    selected_net = models["MLP"][1]
    out.table("Bang_5_5_learning_history", selected_net.history_, "B5.4", "Selected full-train MLP learning curve")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    h = pd.DataFrame(selected_net.history_)
    axes[0].plot(h.epoch, h.loss, label="Train")
    axes[0].plot(h.epoch, h.val_loss, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE + L2", title="Selected MLP learning curves")
    axes[0].legend()
    axes[1].plot(h.epoch, h.val_ap)
    axes[1].set(xlabel="Epoch", ylabel="Validation AP", title="Early-stopping criterion")
    out.figure("Hinh_5_2_learning_curves", fig, "B5.4", "Validation loss uses training-derived class weights; AP selects the checkpoint")
    log("Main PLA and Pocket: full training set")
    pla = Perceptron(epochs=min(cfg.epochs, 30), seed=cfg.seed, pocket=True).fit(variants["original"][0], y)
    last = copy.deepcopy(pla)
    last.w_ = last.last_w_.copy()
    models["PLA"], models["Pocket"] = ("original", last), ("original", pla)
    for name in ("PLA", "Pocket"):
        val_predictions[name] = models[name][1].decision_function(variants["original"][1])
    decision_regions(variants["original"][0][aux], y[aux], cfg, settings, out)
    resampling, beta = imbalance_experiment(variants["original"][0], y, variants["original"][1], vy, cfg, out)
    for name, model in resampling.items():
        models[f"R3_{name}"] = ("original", model)
        val_predictions[f"R3_{name}"] = model.predict_proba(variants["original"][1])
    val_predictions["R3_Undersampling_corrected"] = correct_undersampling(val_predictions["R3_Undersampling"], beta)
    anomaly = anomaly_experiment(raw[:, :30], y, validation[FEATURES].to_numpy(dtype=float), vy, cfg, out)
    normal_vx = anomaly["scaler"].transform(validation[FEATURES].to_numpy(dtype=float))
    for kind, choice in anomaly["choices"].items():
        val_predictions[f"PCA_{kind}"] = anomaly["model"].anomaly_scores(normal_vx, choice["k"])[0 if kind == "T2" else 1]
    label_models = label_budget_experiment(raw[:, :30], y, validation[FEATURES].to_numpy(dtype=float), vy, settings, cfg, out)
    val_predictions["Majority"] = np.zeros(len(vy))
    thresholds = {}
    for name in ("Logistic", "MLP"):
        thresholds[name] = {"F1": select_f1_threshold(vy, val_predictions[name])}
        for c in (2, 5, 10):
            thresholds[name][str(c)] = select_cost_threshold(vy, val_predictions[name], validation.Amount.to_numpy(), c)["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ("Logistic", "MLP")):
        for c in (2, 5, 10):
            ts, costs = cost_curve(vy, val_predictions[name], validation.Amount.to_numpy(), c)
            ax.plot(ts, costs, label=f"c={c}")
        ax.set(xlabel="Risk-score threshold", ylabel="Total cost (dataset monetary units)", title=f"{name}: validation cost")
        ax.legend()
    out.figure("Hinh_6_3_cost_threshold", fig, "R2", "Thresholds selected on validation; alert fees charged for both true and false positives")
    out.table("Bang_6_4_validation_models", [{"model": name, **ranking_metrics(vy, p)} for name, p in val_predictions.items()], "B4.4 R1", "All model choices made using this chronological validation set")
    out.json("frozen_choices", {"MLP_settings": settings, "selected_Logistic_representation": models["Logistic"][0], "selected_MLP_representation": models["MLP"][0], "thresholds": thresholds,
                               "normal_PCA": anomaly["choices"], "aux_n": len(aux), "repeat_seeds": [cfg.child_seed(2000+i) for i in range(cfg.repeats)]}, "B9 B10", "Validation choices frozen before inspecting final test performance")
    return dict(models=models, transforms=transforms, resampling_beta=beta, anomaly=anomaly, label_models=label_models,
                thresholds=thresholds, settings=settings, validation_seconds=time.perf_counter()-start)


def final_evaluation(split, state, cfg, out):
    log("FINAL: evaluate frozen models and thresholds; no model selection on test")
    start = time.perf_counter()
    test = split.test
    y, amount = test.Class.to_numpy(), test.Amount.to_numpy()
    past = np.r_[split.train.Time.to_numpy(), split.validation.Time.to_numpy()]
    variants = transform_test(state["transforms"], test, past)
    predictions = {}
    for name, (variant, model) in state["models"].items():
        if name in ("PLA", "Pocket"):
            score = model.decision_function(variants[variant])
        else:
            score = model.predict_proba(variants[variant])
            if np.asarray(score).ndim == 2:
                score = score[:, 1]
        predictions[name] = score
    predictions["R3_Undersampling_corrected"] = correct_undersampling(predictions["R3_Undersampling"], state["resampling_beta"])
    anomaly = state["anomaly"]
    normal_X = anomaly["scaler"].transform(test[FEATURES].to_numpy(dtype=float))
    for kind, choice in anomaly["choices"].items():
        predictions[f"PCA_{kind}"] = anomaly["model"].anomaly_scores(normal_X, choice["k"])[0 if kind == "T2" else 1]
    predictions["Majority"] = np.zeros(len(y))
    metric_rows = [{"model": name, **ranking_metrics(y, score)} for name, score in predictions.items()]
    out.table("Bang_6_5_test_all_models", metric_rows, "B9.1 R1 R4", "Frozen final test ranking metrics for all predeclared models")
    confidence, difference = bootstrap_ap(y, predictions, cfg.rng(6000), cfg.bootstrap)
    out.table("Bang_6_6_test_AP_confidence", confidence, "B9.1", "95% paired stratified percentile bootstrap, conditional on observed class prevalence")
    out.json("paired_bootstrap_AP_difference", difference, "B9 RQ2", "MLP minus logistic AP difference from the same test bootstrap row multiplicities")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, score in predictions.items():
        precision, recall, _ = precision_recall_curve(y, score)
        fpr, tpr, _ = roc_curve(y, score)
        axes[0].plot(recall, precision, label=f"{name} AP={average_precision_score(y, score):.3f}", linewidth=1)
        axes[1].plot(fpr, tpr, linewidth=1)
    axes[0].axhline(y.mean(), linestyle="--", color="gray")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Frozen test Precision-Recall curves")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Frozen test ROC curves")
    axes[0].legend(fontsize=5, loc="best")
    out.figure("Hinh_6_4_PR_ROC", fig, "R1", "Identical final test transactions for every model; AP is sklearn average_precision_score, not trapezoidal PR-AUC")
    cost_rows = []
    for name in ("Logistic", "MLP"):
        for c in (2, 5, 10):
            for policy, threshold in [("0.5", 0.5), ("F1_validation", state["thresholds"][name]["F1"]), ("Cost_validation", state["thresholds"][name][str(c)])]:
                cost_rows.append({"model": name, "policy": policy, **threshold_metrics(y, predictions[name], amount, threshold, c)})
    out.table("Bang_6_7_test_cost_policies", cost_rows, "R2", "Test costs at frozen validation-optimal cost/F1 thresholds and fixed 0.5; never choose test-optimal thresholds")
    label_rows = []
    original = test[FEATURES].to_numpy(dtype=float)
    for item in state["label_models"]:
        score = item["model"].predict_proba(item["scaler"].transform(original))
        label_rows.append({"repeat": item["repeat"], "fraction": item["fraction"], "fraud_used": item["fraud_used"], "test_AP": average_precision_score(y, score)})
    out.table("Bang_6_8_test_label_budget", label_rows, "R4", "All fixed label-budget models evaluated after validation choices were frozen")
    plot_label_curve(pd.DataFrame(label_rows), "test_AP", "Test AP", out, "Hinh_6_5_labels_test")
    calibration_rows = []
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    for name in ("R3_Weighted_BCE", "R3_Undersampling", "R3_Oversampling", "R3_Undersampling_corrected"):
        probability = predictions[name]
        fraction, mean = calibration_curve(y, probability, n_bins=10, strategy="quantile")
        ax.plot(mean, fraction, "o-", markersize=3, label=name)
        calibration_rows.append({"model": name, "test_AP": average_precision_score(y, probability), "test_Brier": brier_score_loss(y, probability)})
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraud fraction", title="Frozen test reliability")
    ax.legend(fontsize=7)
    out.figure("Hinh_6_6_test_reliability", fig, "R3", "Analytic beta correction learned from training sampling policy only; no test calibration")
    out.table("Bang_6_9_test_calibration", calibration_rows, "R3", "Final test AP/Brier for the three imbalance treatments and corrected undersampling")
    threshold = state["thresholds"]["MLP"]["5"]
    score = predictions["MLP"]
    wrong = np.flatnonzero((score >= threshold) != y)
    # Predeclared error audit: five most costly misses, five highest-score false alerts,
    # then additional errors if one category contains fewer than five records.
    misses = wrong[y[wrong] == 1]
    false = wrong[y[wrong] == 0]
    chosen = list(misses[np.argsort(-amount[misses], kind="stable")[:5]]) + list(false[np.argsort(-score[false], kind="stable")[:5]])
    chosen += [i for i in wrong if i not in chosen][:max(0, 10-len(chosen))]
    errors = []
    for i in chosen:
        errors.append({"source_row": int(test.source_row.iloc[i]), "Time": float(test.Time.iloc[i]), "Amount": float(amount[i]), "actual": int(y[i]),
                       "score": float(score[i]), "threshold": threshold, "error": "FN" if y[i] else "FP",
                       "audit_group": "missed fraud; inspect amount and anonymised-feature overlap" if y[i] else "false alert; inspect tail features and overlap",
                       "interpretation_limit": "Feature anonymity prevents verified causal/customer-behaviour attribution"})
    out.table("Bang_6_10_error_audit", errors, "B9.2", "At least ten actual errors when available, selected by the predeclared audit rule")
    prediction_frame = pd.DataFrame({"source_row": test.source_row.to_numpy(), "Class": y, "Amount": amount, **predictions})
    out.table("test_predictions", prediction_frame, "B9 B10", "Frozen scores used to regenerate all final metrics, confidence intervals and policy tables")
    out.arrays("test_predictions_full_precision",{"source_row":test.source_row.to_numpy(),"Class":y,"Amount":amount,**predictions},"B9 B10","Exact binary scores preserve float64 ordering and ties independently of CSV parsers")
    return {"test_rows": len(y), "test_fraud": int(y.sum()), "paired_bootstrap": difference, "test_seconds": time.perf_counter()-start,
            "error_audit_n": len(errors), "model_count": len(predictions), "selection_rule": "validation AP; cost thresholds from validation only"}
