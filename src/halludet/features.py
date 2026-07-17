import os
import numpy as np
from collections import defaultdict
from halludet.data.tokens import build_token_labels
from halludet.metrics import (
    metric_entropy,
    metric_information_gain,
    metric_kl_divergence,
    metric_confidence_drop,
    metric_semantic_entropy,
    selfcheck_score,
)

def extract_all_features(
    samples,
    extractor,
    compute_selfcheck: bool = True,
    selfcheck_n: int = 3,
    cache_path: str = None,
):
    if cache_path and os.path.exists(cache_path):
        print(f"  [CACHE] Loading features from {cache_path}")
        data   = np.load(cache_path, allow_pickle=True)
        feats  = {k: data[k] for k in ["entropy", "ig", "kl", "conf_drop", "sem_ent", "selfcheck"]}
        labels = data["labels"]
        meta   = data["meta"].tolist()
        return feats, labels, meta

    collectors = defaultdict(list)
    all_labels = []
    meta       = []

    emb_for_sem = getattr(extractor, "_token_emb_norm_gpu", extractor._token_emb_norm)

    for i, s in enumerate(samples):
        print(f"  [{i+1}/{len(samples)}] {s['generator']}  spans={len(s['labels'])}")
        P_ctx, P_no_ctx = extractor.get_distributions(s)
        tok_labels      = build_token_labels(s, extractor.tokenizer)

        T = min(P_ctx.shape[0], len(tok_labels))
        P_ctx, P_no_ctx, tok_labels = P_ctx[:T], P_no_ctx[:T], tok_labels[:T]

        collectors["entropy"].append(metric_entropy(P_ctx))
        collectors["ig"].append(-metric_information_gain(P_ctx, P_no_ctx))
        collectors["kl"].append(metric_kl_divergence(P_ctx, P_no_ctx))
        collectors["conf_drop"].append(metric_confidence_drop(P_ctx))
        collectors["sem_ent"].append(
            metric_semantic_entropy(P_ctx, emb_for_sem)
        )

        if compute_selfcheck:
            sc      = selfcheck_score(s, extractor, n_samples=selfcheck_n)
            sc_len  = min(len(sc), T)
            sc_pad  = np.zeros(T)
            sc_pad[:sc_len] = sc[:sc_len]
            collectors["selfcheck"].append(sc_pad)
        else:
            collectors["selfcheck"].append(np.zeros(T))

        all_labels.append(tok_labels)

        dominant_type = "none"
        if s["labels"]:
            fl = s["labels"][0]
            dominant_type = (
                fl.get("type") or fl.get("label_type") or
                fl.get("hallucination_type") or fl.get("category") or "unspecified"
            )

        meta.extend(
            [{"generator": s["generator"], "halluc_type": dominant_type, "sample_idx": i}] * T
        )

    feats  = {k: np.concatenate(v) for k, v in collectors.items()}
    labels = np.concatenate(all_labels)

    if cache_path:
        print(f"  [CACHE] Saving features to {cache_path}")
        np.savez(cache_path,
                 labels=labels, meta=np.array(meta, dtype=object),
                 **feats)

    return feats, labels, meta
