from __future__ import annotations

import numpy as np
import time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


class Perceptron:
    """PLA and exact Pocket, checking every updated candidate as in slide 25.

    Candidate errors are counted in blocks. Once at least best_errors mistakes
    are found the candidate cannot improve the pocket, so counting stops early.
    This produces exactly the same pocket as a full count after every update.
    """
    def __init__(self, epochs=50, learning_rate=1.0, seed=0, shuffle=True, pocket=False):
        self.epochs, self.learning_rate, self.seed = epochs, learning_rate, seed
        self.shuffle, self.pocket = shuffle, pocket

    def fit(self, X, y):
        X = np.c_[np.asarray(X, dtype=float), np.ones(len(X))]
        labels = np.where(np.asarray(y) == 1, 1.0, -1.0)
        w = np.zeros(X.shape[1])
        best, best_errors, updates = w.copy(), len(y), 0
        # Inspect minority rows first to reject bad candidates quickly. This
        # changes only counting order, never the training order or objective.
        evaluation_order = np.r_[np.flatnonzero(labels == 1), np.flatnonzero(labels == -1)]
        eval_X, eval_y = X[evaluation_order], labels[evaluation_order]
        rng = np.random.default_rng(self.seed)
        self.history_ = []
        for epoch in range(self.epochs):
            for i in (rng.permutation(len(y)) if self.shuffle else np.arange(len(y))):
                if labels[i] * (X[i] @ w) <= 0:
                    w += self.learning_rate * labels[i] * X[i]
                    updates += 1
                    if self.pocket:
                        candidate_errors = 0
                        for start in range(0, len(y), 4096):
                            candidate_errors += int(np.count_nonzero(eval_y[start:start+4096] * (eval_X[start:start+4096] @ w) <= 0))
                            if candidate_errors >= best_errors:
                                break
                        if candidate_errors < best_errors:
                            best, best_errors = w.copy(), candidate_errors
            errors = int(np.count_nonzero(labels * (X @ w) <= 0))
            if errors < best_errors:
                best, best_errors = w.copy(), errors
            self.history_.append({"epoch": epoch + 1, "errors": errors, "pocket_errors": best_errors, "updates": updates})
            if errors == 0:
                break
        self.last_w_, self.best_w_ = w.copy(), best
        self.w_ = best if self.pocket else w
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.w_[:-1] + self.w_[-1]


def separability_lp(X, y, time_limit=90):
    """Exact full-set feasibility via memory-bounded constraint generation.

    An infeasible subset proves the entire set infeasible. A feasible subset
    proves full feasibility only after checking every original inequality.
    Violated original rows are added until one certificate is obtained.
    """
    X = np.c_[np.asarray(X, dtype=float), np.ones(len(X))]
    labels = np.where(np.asarray(y) == 1, 1.0, -1.0)
    initial = np.unique(np.r_[np.flatnonzero(labels == 1), np.linspace(0, len(y)-1, min(2000, len(y)), dtype=int)])
    selected = initial
    start = time.perf_counter()
    rounds = 0
    while True:
        rounds += 1
        remaining = time_limit-(time.perf_counter()-start)
        if remaining <= 0:
            return {"status": 1, "conclusion": "inconclusive", "message": "Constraint-generation time limit", "n_constraints": len(y), "n_constraints_used": len(selected), "rounds": rounds-1}
        constraints = -labels[selected, None]*X[selected]
        result = linprog(np.zeros(X.shape[1]), A_ub=csr_matrix(constraints), b_ub=-np.ones(len(selected)),
                         bounds=[(None, None)]*X.shape[1], method="highs-ds", options={"time_limit": remaining, "presolve": False})
        attempts = [{"method": "highs-ds", "status": int(result.status), "message": result.message}]
        # Multiplying an inequality and its RHS by the same positive value
        # preserves its feasible set and can avoid solver numerical failures.
        if result.status == 4:
            remaining = time_limit-(time.perf_counter()-start)
            if remaining > 0:
                row_scale = np.maximum(np.linalg.norm(constraints, axis=1), 1e-12)
                result = linprog(np.zeros(X.shape[1]), A_ub=csr_matrix(constraints/row_scale[:, None]),
                                 b_ub=-1/row_scale, bounds=[(None, None)]*X.shape[1], method="highs-ipm",
                                 options={"time_limit": remaining, "presolve": False})
                attempts.append({"method": "highs-ipm, positive row scaling", "status": int(result.status), "message": result.message})
        out = {"status": int(result.status), "message": result.message, "n_constraints": len(y),
               "n_constraints_used": len(selected), "rounds": rounds, "constraint_indices": selected,
               "conclusion": "not_linearly_separable" if result.status == 2 else "inconclusive", "solver_attempts": attempts}
        if not result.success:
            return out
        margins = labels*(X@result.x)
        violated = np.flatnonzero(margins < 1-1e-7)
        if not len(violated):
            out.update(conclusion="separable", minimum_signed_margin=float(margins.min()))
            return out
        worst = violated[np.argsort(margins[violated], kind="stable")[:2000]]
        updated = np.union1d(selected, worst)
        if len(updated) == len(selected):
            out["message"] = "Numerical tolerance prevents a certified full-set conclusion"
            return out
        selected = updated
