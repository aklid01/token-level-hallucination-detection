import numpy as np
from halludet.models.classifiers import make_scaler, add_interactions, make_main_clf
from halludet.evaluation.metrics import eval_row

COMPOSITE_STEPS_WITH_SC = [
    ("Entropy only (Baseline 1)",       ["entropy"]),
    ("SelfCheckGPT (Baseline 2)",        ["selfcheck"]),
    ("+ Information Gain",               ["entropy", "ig"]),
    ("+ KL divergence",                  ["entropy", "ig", "kl"]),
    ("+ Confidence drop",                ["entropy", "ig", "kl", "conf_drop"]),
    ("+ Semantic entropy",               ["entropy", "ig", "kl", "conf_drop", "sem_ent"]),
    ("Full composite (all)",             ["entropy", "ig", "kl", "conf_drop", "sem_ent", "selfcheck"]),
]

COMPOSITE_STEPS_NO_SC = [
    ("Entropy only (Baseline 1)",       ["entropy"]),
    ("+ Information Gain",               ["entropy", "ig"]),
    ("+ KL divergence",                  ["entropy", "ig", "kl"]),
    ("+ Confidence drop",                ["entropy", "ig", "kl", "conf_drop"]),
    ("+ Semantic entropy",               ["entropy", "ig", "kl", "conf_drop", "sem_ent"]),
    ("Full composite (all)",             ["entropy", "ig", "kl", "conf_drop", "sem_ent"]),
]

def build_composite(train_feats, train_labels, test_feats, test_labels, use_selfcheck=True):
    print("\n=== Experiment 2 — Incremental Composite ===")
    steps = COMPOSITE_STEPS_WITH_SC if use_selfcheck else COMPOSITE_STEPS_NO_SC
    results = []
    for label, keys in steps:
        scaler = make_scaler()

        X_tr_raw = np.column_stack([train_feats[k] for k in keys])
        X_te_raw = np.column_stack([test_feats[k]  for k in keys])

        tr_mask  = np.isfinite(X_tr_raw).all(axis=1)
        X_tr_s   = scaler.fit_transform(X_tr_raw[tr_mask])
        y_tr     = train_labels[tr_mask]
        X_tr     = add_interactions(X_tr_s)

        te_mask  = np.isfinite(X_te_raw).all(axis=1)
        X_te_s   = scaler.transform(X_te_raw[te_mask])
        y_te     = test_labels[te_mask]
        X_te     = add_interactions(X_te_s)

        clf = make_main_clf()
        clf.fit(X_tr, y_tr)
        scores = clf.predict_proba(X_te)[:, 1]
        val_scores = clf.predict_proba(X_tr)[:, 1]
        results.append(eval_row(label, scores, y_te, val_scores=val_scores, val_labels=y_tr))

    return results
