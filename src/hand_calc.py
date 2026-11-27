"""Numerical reference for students to independently reproduce Appendix A.

These are computed reference values, not a claim that hand calculations were
performed by students. The report explicitly preserves that distinction.
"""
from __future__ import annotations

import numpy as np

from .common import sigmoid
from .features import PCA, fisher_scores
from .mlp import MLP
from .optim_linear import logistic_loss_grad


def hand_reference(X, y, names, seed, source_rows):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    scores = fisher_scores(X, y)
    columns = np.argsort(-scores, kind="stable")[:2]
    rng = np.random.default_rng(seed)
    p = rng.choice(np.flatnonzero(y == 1), 3, replace=False)
    n = rng.choice(np.flatnonzero(y != 1), 3, replace=False)
    idx = np.array([p[0], n[0], p[1], n[1], p[2], n[2]])
    x, labels = X[idx][:, columns], y[idx]
    # Unweighted, unregularised logistic example required by B7.1.
    extended = np.c_[x, np.ones(6)]
    initial_prediction = np.full(6, 0.5)
    gradient = extended.T @ (initial_prediction - labels) / 6
    new = -0.1 * gradient
    old_loss = float(np.log(2))
    new_prediction = sigmoid(extended @ new)
    new_loss = float(np.mean(np.logaddexp(0, extended @ new) - labels * (extended @ new)))
    reference_loss, reference_w, reference_b = logistic_loss_grad(x, labels, np.zeros(2), 0)
    logistic = dict(prediction_initial=initial_prediction, loss_initial=old_loss, gradient=gradient,
                    new_parameters=new, prediction_after=new_prediction, loss_after=new_loss,
                    independent_core_max_abs_error=float(max(abs(reference_loss-old_loss), np.max(np.abs(np.r_[reference_w, reference_b]-gradient)))))
    w, steps = np.zeros(3), []
    for i, (row, label) in enumerate(zip(extended, np.where(labels == 1, 1, -1))):
        g = float(row @ w)
        update = label * g <= 0
        if update:
            w += label * row
        steps.append({"step": i + 1, "y": int(label), "g": g, "y_g": label*g, "update": bool(update), "w1": w[0], "w2": w[1], "bias": w[2]})
    # Neuron rows in assignment -> transpose for X @ W implementation.
    w1 = np.array([[0.2, -0.3], [0.4, 0.1]])
    w2 = np.array([0.5, -0.6])
    first, target = x[0], labels[0]
    z1, b1, b2 = w1 @ first, np.zeros(2), 0.0
    a1 = sigmoid(z1)
    z2 = float(w2 @ a1)
    prediction = float(sigmoid(z2))
    delta2 = prediction - target
    delta1 = delta2 * w2 * a1 * (1-a1)
    dw1, dw2 = np.outer(delta1, first), delta2*a1
    updated_w1, updated_b1 = w1-0.5*dw1, b1-0.5*delta1
    updated_w2, updated_b2 = w2-0.5*dw2, b2-0.5*delta2
    updated_z = float(updated_w2 @ sigmoid(updated_w1 @ first + updated_b1) + updated_b2)
    eps = 1e-5
    perturb = np.zeros_like(w1)
    perturb[0, 0] = eps
    def sample_loss(matrix):
        z = float(w2 @ sigmoid(matrix @ first))
        return float(np.logaddexp(0, z)-target*z)
    numeric = (sample_loss(w1+perturb)-sample_loss(w1-perturb))/(2*eps)
    net = MLP(hidden=(2,), activation="sigmoid", l2=0).initialize(2)
    net.weights_ = [w1.T.copy(), w2[:, None].copy()]
    net.biases_ = [b1.copy(), np.array([b2])]
    core_loss, core_dw, core_db = net.loss_grad(first[None, :], np.array([target]))
    mlp = dict(x=first, y=int(target), W1_rows_neurons=w1, w2=w2, z1=z1, a1=a1, z2=z2, prediction=prediction,
               loss=core_loss, delta2=delta2, delta1=delta1, dW1=dw1, db1=delta1, dw2=dw2, db2=delta2,
               W1_new=updated_w1, b1_new=updated_b1, w2_new=updated_w2, b2_new=updated_b2,
               loss_after=float(np.logaddexp(0, updated_z)-target*updated_z), finite_difference_dW1_00=float(numeric),
               independent_core_max_abs_error=float(max(np.max(abs(core_dw[0].T-dw1)), np.max(abs(core_dw[1].ravel()-dw2)), np.max(abs(core_db[0]-delta1)))))
    pca = PCA(2).fit(x)
    pos, neg = x[labels == 1], x[labels == 0]
    mp, mn = pos.mean(axis=0), neg.mean(axis=0)
    sw = (pos-mp).T@(pos-mp) + (neg-mn).T@(neg-mn)
    ridge = 1e-3 if np.linalg.matrix_rank(sw) < 2 else 0.0
    direction = np.linalg.solve(sw+ridge*np.eye(2), mp-mn)
    direction /= np.linalg.norm(direction)
    # Keep positive class on the positive side, resolving sign consistently.
    if direction @ (mp-mn) < 0:
        direction *= -1
    reduction = dict(mean=x.mean(axis=0), covariance=pca.covariance_, eigenvalues=pca.eigenvalues_, eigenvectors_columns=pca.components_.T,
                     explained_variance_ratio=pca.explained_variance_ratio_, first_projection=pca.transform(x[:1]),
                     m_positive=mp, m_negative=mn, SW=sw, ridge=ridge, lda_direction=direction, lda_projection=x@direction)
    return dict(seed=seed, feature_names=[names[i] for i in columns], feature_indices=columns, train_indices=idx,
                source_rows=np.asarray(source_rows)[idx], samples=x, labels=labels, logistic=logistic,
                pla_steps=steps, mlp=mlp, pca_lda=reduction,
                student_action="Independently calculate with 4-decimal presentation; compare to these computed reference values within 1e-4.")
