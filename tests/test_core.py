import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import average_precision_score

from src.common import balanced_weights
from src.data_prep import FEATURES, prepare_data
from src.evaluate import bootstrap_ap, correct_undersampling, cost_curve, threshold_metrics
from src.features import PCA, FisherLDA, ZScore, causal_density
from src.mlp import MLP, stratified_batches
from src.optim_linear import LogisticGD, gradient_check
from src.perceptron import Perceptron, separability_lp


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2032)
        self.X = self.rng.normal(size=(30, 3))
        self.y = (self.X[:, 0] + 0.5*self.X[:, 1] > 0).astype(int)

    def test_weighted_regularized_logistic_gradient(self):
        check = gradient_check(self.X, self.y, self.rng.normal(size=3), 0.3, balanced_weights(self.y), l2=0.17)
        self.assertLess(check["relative_error"], 1e-6)

    def test_mlp_every_parameter_two_architectures_and_activations(self):
        for hidden in [(3,), (3, 2)]:
            for activation in ["sigmoid", "relu"]:
                net = MLP(hidden=hidden, activation=activation, init="xavier", l2=0.03, seed=2032).initialize(3)
                if activation == "relu":
                    # Two-sided finite differences are undefined at a ReLU kink.
                    # Nonzero test biases avoid exact zeros from inactive layers.
                    for bias in net.biases_[:-1]:
                        bias[:] = 0.13
                checks = net.gradient_check(self.X[:5], self.y[:5], np.linspace(0.2, 1.8, 5))
                for check in checks:
                    self.assertLess(check["relative_error"], 1e-6, (hidden, activation, check))

    def test_pca_reference_reconstruction_and_sign(self):
        model, reference = PCA(3).fit(self.X), ReferencePCA(svd_solver="full").fit(self.X)
        np.testing.assert_allclose(model.eigenvalues_, reference.explained_variance_, atol=1e-6)
        np.testing.assert_allclose(model.inverse_transform(model.transform(self.X)), self.X, atol=1e-10)
        for row in model.components_:
            self.assertGreaterEqual(row[np.argmax(abs(row))], 0)

    def test_lda_matches_fisher_direction(self):
        model = FisherLDA().fit(self.X, self.y)
        expected = np.linalg.solve(model.sw_ + 1e-6*np.eye(3), model.m1_ - model.m0_)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(model.direction_, expected, atol=1e-8)

    def test_causal_density_no_future_or_tie_leakage(self):
        time = np.array([0, 1, 1, 3, 301], dtype=float)
        np.testing.assert_allclose(causal_density(time) * 300, [0, 1, 1, 3, 1])
        np.testing.assert_allclose(causal_density(time[:3]), causal_density(np.r_[time[:3], [1000, 2000]])[:3])
        np.testing.assert_allclose(causal_density(time[3:], time[:3]), causal_density(time)[3:])

    def test_batches_no_double_rebalancing_or_dropped_samples(self):
        y = np.r_[np.zeros(101, dtype=int), np.ones(3, dtype=int)]
        batches = list(stratified_batches(y, 10, self.rng))
        self.assertEqual(len(batches), 3)
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(y)))
        self.assertTrue(all(len(np.unique(y[i])) == 2 for i in batches))

    def test_perceptron_tie_update_eta_invariance_and_pocket(self):
        a = Perceptron(epochs=8, seed=2032, learning_rate=1).fit(self.X, self.y)
        b = Perceptron(epochs=8, seed=2032, learning_rate=0.1).fit(self.X, self.y)
        np.testing.assert_array_equal(np.sign(a.decision_function(self.X)), np.sign(b.decision_function(self.X)))
        np.testing.assert_allclose(a.w_ * 0.1, b.w_, atol=1e-12)
        pocket = Perceptron(epochs=8, seed=2032, pocket=True).fit(self.X, self.y)
        self.assertLessEqual(np.sum(np.where(self.y == 1, 1, -1) * pocket.decision_function(self.X) <= 0), min(x["errors"] for x in pocket.history_))

    def test_pocket_matches_full_count_after_every_update(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        extended, labels = np.c_[X, np.ones(4)], np.where(y == 1, 1, -1)
        w, best, errors = np.zeros(3), np.zeros(3), len(y)
        rng = np.random.default_rng(2032)
        for epoch in range(7):
            for i in rng.permutation(len(y)):
                if labels[i]*(extended[i]@w) <= 0:
                    w += labels[i]*extended[i]
                    candidate = int(np.sum(labels*(extended@w) <= 0))
                    if candidate < errors:
                        best, errors = w.copy(), candidate
        model = Perceptron(epochs=7, seed=2032, pocket=True).fit(X, y)
        np.testing.assert_allclose(model.w_, best)

    def test_lp_separable_and_xor_infeasible(self):
        self.assertEqual(separability_lp(self.X, self.y)["conclusion"], "separable")
        self.assertEqual(separability_lp([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0])["conclusion"], "not_linearly_separable")

    def test_cost_counts_true_positive_alerts_and_handles_ties(self):
        y, score, amount = np.array([1, 0, 1]), np.array([0.8, 0.8, 0.1]), np.array([100, 20, 3])
        thresholds, costs = cost_curve(y, score, amount, 5)
        for threshold, cost in zip(thresholds, costs):
            self.assertAlmostEqual(cost, threshold_metrics(y, score, amount, threshold, 5)["cost"])
        self.assertEqual(threshold_metrics(y, score, amount, 0.8, 5)["cost"], 13)

    def test_undersampling_bayes_correction_preserves_order(self):
        probability = np.array([0, 0.1, 0.5, 0.9, 1])
        np.testing.assert_allclose(correct_undersampling(probability, 1), probability)
        self.assertAlmostEqual(correct_undersampling(np.array([0.5]), 0.1)[0], 1/11)
        self.assertTrue(np.all(np.diff(correct_undersampling(probability, 0.1)) > 0))

    def test_bootstrap_exact_tied_score_ap_and_pairing(self):
        y = np.array([0, 0, 0, 1, 1])
        score = np.array([0.2, 0.4, 0.4, 0.4, 0.9])
        rows, delta = bootstrap_ap(y, {"MLP": score, "Logistic": score}, self.rng, 20)
        self.assertAlmostEqual(rows[0]["AP"], average_precision_score(y, score))
        self.assertEqual(delta["CI_low"], 0)
        self.assertEqual(delta["CI_high"], 0)
        self.assertFalse(delta["significant_95pct"])

    def test_cached_rank_bootstrap_matches_sklearn_weighted_ap(self):
        y=np.array([0,0,0,1,1])
        score=np.array([0.2,0.4,0.4,0.4,0.9])
        rows,_=bootstrap_ap(y,{"model":score},np.random.default_rng(2032),37)
        rng=np.random.default_rng(2032)
        expected=[]
        pos,neg=np.flatnonzero(y==1),np.flatnonzero(y==0)
        for _ in range(37):
            weights=np.empty(len(y))
            weights[pos]=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)))
            weights[neg]=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)))
            expected.append(average_precision_score(y,score,sample_weight=weights))
        np.testing.assert_allclose([rows[0]["CI_low"],rows[0]["CI_high"]],np.quantile(expected,[.025,.975]),atol=1e-14)

    def test_gradient_checker_rejects_deliberate_bp2_fault(self):
        from reporting.diagnostics import MissingActivationDerivative
        net=MissingActivationDerivative(hidden=(4,3),activation="sigmoid",seed=2032,l2=.001).initialize(3)
        checks=net.gradient_check(self.X[:6],self.y[:6])
        self.assertTrue(any(not row["passed"] for row in checks))

    def test_duplicate_removal_and_temporal_split(self):
        n = 30
        frame = pd.DataFrame(self.rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
        frame.Time = np.arange(n)
        frame.Amount = abs(frame.Amount)
        frame["Class"] = np.arange(n) % 2
        frame = pd.concat([frame.iloc[::-1], frame.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            frame.to_csv(path, index=False)
            split = prepare_data(path)
            self.assertEqual(split.audit["duplicates_removed"], 1)
            self.assertEqual([len(split.train), len(split.validation), len(split.test)], [18, 6, 6])
            self.assertLessEqual(split.train.Time.max(), split.validation.Time.min())
            scaler = ZScore().fit(split.train[FEATURES])
            np.testing.assert_allclose(scaler.mean_, split.train[FEATURES].mean(), atol=1e-12)

    def test_logistic_learning_reduces_loss(self):
        model = LogisticGD(learning_rate=0.1, epochs=30, batch_size=10, seed=2032).fit(self.X, self.y)
        self.assertLess(model.history_[-1]["loss"], model.history_[0]["loss"])


if __name__ == "__main__":
    unittest.main()
