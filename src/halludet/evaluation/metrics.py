import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from scipy.stats import spearmanr

def auroc(scores, labels):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return roc_auc_score(labels, scores)

def f1_at_best_threshold(scores, labels):
    best = 0.0
    for pct in np.arange(10, 91, 5):
        t     = np.percentile(scores, pct)
        preds = (scores >= t).astype(int)
        best  = max(best, f1_score(labels, preds, zero_division=0))
    return best

def best_threshold(val_scores, val_labels):
    val_scores = np.asarray(val_scores)
    val_labels = np.asarray(val_labels)
    finite = np.isfinite(val_scores)
    vs, vl = val_scores[finite], val_labels[finite]
    best_t, best_f1 = 0.0, -1.0
    for pct in np.arange(10, 91, 5):
        t     = np.percentile(vs, pct)
        preds = (vs >= t).astype(int)
        f1    = f1_score(vl, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t

def f1_at_threshold(scores, labels, threshold):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    preds  = (scores >= threshold).astype(int)
    return f1_score(labels, preds, zero_division=0)

def spearman_rho(scores, labels):
    rho, _ = spearmanr(scores, labels)
    return float(rho) if not np.isnan(rho) else 0.0

def ece(scores, labels, n_bins: int = 10):
    bins = np.linspace(0, 1, n_bins + 1)
    err  = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (scores >= lo) & (scores < hi)
        if not mask.any():
            continue
        err += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    return float(err)

def bootstrap_ci(scores, labels, n_iter: int = 500, alpha: float = 0.05):
    n    = len(scores)
    boot = []
    for _ in range(n_iter):
        idx = np.random.choice(n, n, replace=True)
        if len(np.unique(labels[idx])) > 1:
            a = auroc(scores[idx], labels[idx])
            if not np.isnan(a):
                boot.append(a)
    if not boot:
        return 0.0, 0.0
    lo = np.percentile(boot, 100 * alpha / 2)
    hi = np.percentile(boot, 100 * (1 - alpha / 2))
    return lo, hi

def eval_row(name, scores, labels, val_scores=None, val_labels=None, print_it: bool = True):
    scores = np.array(scores)
    labels = np.array(labels)
    valid  = np.isfinite(scores)
    cs, cl = scores[valid], labels[valid]

    if len(cs) == 0:
        if print_it:
            print(f"  {name:<42} ERROR: All scores were NaN/Inf")
        return None

    a       = auroc(cs, cl)
    if val_scores is not None and val_labels is not None:
        thr = best_threshold(val_scores, val_labels)
        f1  = f1_at_threshold(cs, cl, thr)
    else:
        f1  = f1_at_best_threshold(cs, cl)
    rho     = spearman_rho(cs, cl)
    e       = ece(cs, cl)
    lo, hi  = bootstrap_ci(cs, cl)

    if print_it:
        print(
            f"  {name:<42} AUROC={a:.4f} [{lo:.3f},{hi:.3f}]"
            f"  F1={f1:.4f}  ρ={rho:.4f}  ECE={e:.4f}"
        )
    return dict(name=name, auroc=a, f1=f1, rho=rho, ece=e, ci_lo=lo, ci_hi=hi)
