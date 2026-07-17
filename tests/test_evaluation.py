import numpy as np
from halludet.evaluation.metrics import auroc, ece, bootstrap_ci, f1_at_best_threshold, best_threshold, f1_at_threshold

def test_auroc_nan_on_single_class():
    scores = np.array([0.1, 0.2, 0.3])
    labels = np.array([0, 0, 0])
    a = auroc(scores, labels)
    assert np.isnan(a)

def test_ece_bounds():
    scores = np.array([0.1, 0.8, 0.3, 0.9])
    labels = np.array([0, 1, 0, 1])
    err = ece(scores, labels)
    assert 0.0 <= err <= 1.0

def test_bootstrap_ci_bounds():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    lo, hi = bootstrap_ci(scores, labels, n_iter=10)
    assert lo <= hi

def test_f1_best_threshold():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    f1 = f1_at_best_threshold(scores, labels)
    assert f1 == 1.0

def test_f1_validation_vs_leaky():
    val_scores = np.array([0.1, 0.2, 0.6, 0.7])
    val_labels = np.array([0, 0, 1, 1])

    test_scores = np.array([0.1, 0.4, 0.6, 0.7])
    test_labels = np.array([0, 1, 0, 1])

    leaky_f1 = f1_at_best_threshold(test_scores, test_labels)
    thr = best_threshold(val_scores, val_labels)
    val_tuned_f1 = f1_at_threshold(test_scores, test_labels, thr)

    assert val_tuned_f1 <= leaky_f1
