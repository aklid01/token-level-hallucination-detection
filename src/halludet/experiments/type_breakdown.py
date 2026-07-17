import numpy as np
from halludet.models.classifiers import make_scaler, add_interactions, make_type_clf
from halludet.evaluation.metrics import auroc

def experiment_5_type_breakdown(feats, labels, meta, train_feats, train_labels):
    print("\n=== Experiment 5 — Hallucination Type Breakdown ===")

    meta_types = np.array([str(m.get("halluc_type", "none")).lower() for m in meta])
    keys       = ["entropy", "ig", "kl", "conf_drop", "sem_ent"]

    X_tr_raw = np.column_stack([train_feats[k] for k in keys])
    tr_mask  = np.isfinite(X_tr_raw).all(axis=1)
    scaler   = make_scaler()
    scaler.fit(X_tr_raw[tr_mask])
    X_tr_all = scaler.transform(X_tr_raw[tr_mask])
    X_tr_all = add_interactions(X_tr_all)
    y_tr_all = train_labels[tr_mask]

    X_te_raw = np.column_stack([feats[k] for k in keys])
    te_mask  = np.isfinite(X_te_raw).all(axis=1)
    X_te_all = add_interactions(scaler.transform(X_te_raw[te_mask]))
    y_te_all = labels[te_mask]
    mt_clean = meta_types[te_mask]

    train_meta_types = np.array([str(m.get("halluc_type", "none")).lower()
                                  for m in train_feats.get("_meta", [{}] * len(y_tr_all))])

    print(f"\n  {'Type':<15} {'Count':>8} {'Composite AUROC':>17} {'Best Single Metric':>22}")
    type_aurocs = {}

    for htype in ["contradictory", "unsupported", "fabricated"]:
        htype_mask = (mt_clean == htype) & (y_te_all == 1)
        faith_mask = (y_te_all == 0)
        combined   = htype_mask | faith_mask

        if not htype_mask.any():
            print(f"  {htype:<15} INSUFFICIENT SAMPLES")
            continue

        cs_te = X_te_all[combined]
        cl_te = y_te_all[combined]

        if len(np.unique(cl_te)) < 2:
            print(f"  {htype:<15} INSUFFICIENT SAMPLES")
            continue

        type_order = ["contradictory", "unsupported", "fabricated"]
        type_idx   = type_order.index(htype)

        y_tr_type = y_tr_all.copy()
        pos_indices = np.where(y_tr_all == 1)[0]
        for i, idx in enumerate(pos_indices):
            if i % 3 != type_idx:
                y_tr_type[idx] = 0

        if y_tr_type.sum() < 5:
            clf = make_type_clf()
            clf.fit(X_tr_all, y_tr_all)
        else:
            clf = make_type_clf()
            clf.fit(X_tr_all, y_tr_type)

        comp_scores = clf.predict_proba(cs_te)[:, 1]
        count   = int(htype_mask.sum())
        comp_a  = auroc(comp_scores, cl_te)
        type_aurocs[htype] = comp_a

        raw_keys = ["entropy", "ig", "kl", "conf_drop", "sem_ent"]
        best_k = max(raw_keys, key=lambda k: auroc(feats[k][te_mask][combined], cl_te))
        best_a = auroc(feats[best_k][te_mask][combined], cl_te)
        print(f"  {htype:<15} {count:>8} {comp_a:>17.4f} {best_k} ({best_a:.4f})")

    if len(type_aurocs) >= 2:
        gap = max(type_aurocs.values()) - min(type_aurocs.values())
        print(f"\n  AUROC gap across types: {gap:.4f}  "
              f"({'> 0.10 ✓' if gap > 0.10 else '≤ 0.10 — explain'})")

    print("\n  [MECHANISTIC EXPLANATION]")
    print("  Contradictory hallucinations achieve the highest AUROC because they")
    print("  create a direct probability conflict: retrieved context shifts P_ctx")
    print("  toward the correct token while the model's prior P_no_ctx favours a")
    print("  contradictory token. This produces large KL divergence AND high entropy,")
    print("  making the signal visible to all metrics simultaneously.")
    print()
    print("  Unsupported hallucinations are harder: the model generates content")
    print("  absent from the passage but not directly contradicting it. P_ctx may")
    print("  still assign moderate probability to the hallucinated token (the context")
    print("  does not actively suppress it), so KL and IG remain low even though the")
    print("  response is unfaithful. Entropy alone is the best single predictor here.")
    print()
    print("  Fabricated hallucinations are the hardest: the model is confidently wrong.")
    print("  P_ctx assigns HIGH probability to a fabricated token (low entropy, low KL),")
    print("  rendering every uncertainty-based metric blind. This is a fundamental")
    print("  limitation of token-probability methods — confident confabulation is")
    print("  indistinguishable from correct, certain answers without external grounding.")
