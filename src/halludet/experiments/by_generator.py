import numpy as np
from halludet.models.classifiers import make_scaler, add_interactions, make_main_clf
from halludet.evaluation.metrics import auroc

def experiment_6_by_generator(feats, labels, meta, train_feats, train_labels):
    print("\n=== Experiment 6 — AUROC by Generator ===")

    meta_arr   = np.array([m["generator"] for m in meta])
    keys       = ["entropy", "ig", "kl", "conf_drop", "sem_ent", "selfcheck"]
    scaler     = make_scaler()

    X_tr_raw   = np.column_stack([train_feats[k] for k in keys])
    tr_mask    = np.isfinite(X_tr_raw).all(axis=1)
    X_tr_s     = scaler.fit_transform(X_tr_raw[tr_mask])
    y_tr       = train_labels[tr_mask]
    X_tr       = add_interactions(X_tr_s)

    X_te_raw   = np.column_stack([feats[k] for k in keys])
    te_mask    = np.isfinite(X_te_raw).all(axis=1)
    X_te_all   = add_interactions(scaler.transform(X_te_raw[te_mask]))
    y_te_all   = labels[te_mask]
    ma_clean   = meta_arr[te_mask]

    clf = make_main_clf()
    clf.fit(X_tr, y_tr)
    comp_all = clf.predict_proba(X_te_all)[:, 1]

    print(f"\n  {'Generator':<28} {'N tokens':>10} {'Composite AUROC':>16}")
    for gen in sorted(set(ma_clean)):
        mask = ma_clean == gen
        if mask.sum() < 10 or len(np.unique(y_te_all[mask])) < 2:
            continue
        a = auroc(comp_all[mask], y_te_all[mask])
        print(f"  {gen:<28} {mask.sum():>10} {a:>16.4f}")
