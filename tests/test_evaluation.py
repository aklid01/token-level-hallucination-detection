import numpy as np
from halludet.evaluation.metrics import auroc, ece, bootstrap_ci, f1_at_best_threshold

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
