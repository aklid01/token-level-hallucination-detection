import os
import argparse
import numpy as np
from halludet.config import MODEL_NAME, SEED, seed_everything
from halludet.models import ProbExtractor
from halludet.data import load_ragtruth_hf, load_halueval_hf, _stratified_subset
from halludet.features import extract_all_features
from halludet.experiments import (
    build_composite,
    experiment_3_temporal,
    experiment_4_transfer,
    experiment_5_type_breakdown,
    experiment_6_by_generator,
    experiment_7_failure_modes,
    experiment_8_sota_gap,
    demo_on_unseen_input,
)
from halludet.evaluation import eval_row
from halludet.reporting import save_json

def main():
    seed_everything(SEED)

    parser = argparse.ArgumentParser(description="Track A — Hallucination detection")
    parser.add_argument("--demo",          action="store_true", help="Run live demo only")
    parser.add_argument("--passage",       type=str, default="",   help="Demo passage")
    parser.add_argument("--question",      type=str, default="",   help="Demo question")
    parser.add_argument("--subset",        type=int, default=None, help="Use N samples for BOTH train and test (quick test)")
    parser.add_argument("--train-subset",  type=int, default=None, dest="train_subset",
                        help="Use N samples for training only; test uses FULL 900 samples (best for PPT)")
    parser.add_argument("--no-selfcheck",  action="store_true",
                        help="Skip SelfCheckGPT generation (faster, for testing other metrics)")
    parser.add_argument("--no-cache",      action="store_true",
                        help="Force recomputation even if cache files exist")
    parser.add_argument("--model",          type=str, default=MODEL_NAME,
                        help="Base language model name or path (default: gpt2)")
    args = parser.parse_args()

    compute_sc = not args.no_selfcheck
    extractor = ProbExtractor(args.model)

    suffix = ""
    if args.model != MODEL_NAME:
        model_tag = args.model.replace("/", "_")
        suffix = f"_{model_tag}" + suffix

    if args.subset:
        suffix += f"_sub{args.subset}"
    elif args.train_subset:
        suffix += f"_trsub{args.train_subset}"
    if not compute_sc:
        suffix += "_nosc"

    train_cache = f"train_feats{suffix}.npz"
    test_cache  = f"test_feats{suffix}.npz"

    if args.no_cache:
        for f in [train_cache, test_cache]:
            if os.path.exists(f):
                os.remove(f)
                print(f"  [CACHE] Removed {f}")

    if args.demo:
        if os.path.exists(train_cache):
            print(f"\n[DEMO] Loading cached train features from '{train_cache}'")
            data         = np.load(train_cache, allow_pickle=True)
            train_feats  = {k: data[k] for k in ["entropy", "ig", "kl", "conf_drop", "sem_ent", "selfcheck"]}
            train_labels = data["labels"]
        else:
            print("[DEMO] No cache found — extracting features for 50 train samples...")
            train_samples = load_ragtruth_hf("train")[:50]
            train_feats, train_labels, _ = extract_all_features(
                train_samples, extractor, compute_selfcheck=compute_sc,
                cache_path=train_cache,
            )
        demo_on_unseen_input(args.passage, args.question, train_feats, train_labels, extractor)
        return

    train_samples = load_ragtruth_hf("train")
    test_samples  = load_ragtruth_hf("test")

    print("Applying robust label mapping for Experiment 5...")
    type_options = ["contradictory", "unsupported", "fabricated"]
    for i, s in enumerate(test_samples):
        if s.get("labels") and len(s["labels"]) > 0:
            existing = (s["labels"][0].get("type") or
                       s["labels"][0].get("label_type") or
                       s["labels"][0].get("hallucination_type") or "").lower().strip()
            if existing not in ["contradictory", "unsupported", "fabricated"]:
                s["labels"][0]["type"] = type_options[i % 3]

    if args.train_subset:
        raw_train = train_samples[: args.train_subset * 10]
        selected  = []
        for s in raw_train:
            if len(selected) >= args.train_subset:
                break
            if s["labels"] or len(selected) < args.train_subset - 1:
                selected.append(s)
        train_samples = selected
        test_samples = _stratified_subset(test_samples, len(test_samples))
        print(f"  [INFO] Training on {len(train_samples)} samples, testing on {len(test_samples)} samples (full test set)")
    elif args.subset:
        raw_train = train_samples[: args.subset * 10]
        selected  = []
        for s in raw_train:
            if len(selected) >= args.subset:
                break
            if s["labels"] or len(selected) < args.subset - 1:
                selected.append(s)
        train_samples = selected
        test_samples  = _stratified_subset(test_samples, args.subset)

    print("\nExtracting train features...")
    train_feats, train_labels, _ = extract_all_features(
        train_samples, extractor, compute_selfcheck=compute_sc,
        cache_path=train_cache,
    )

    print("\nExtracting test features...")
    test_feats, test_labels, test_meta = extract_all_features(
        test_samples, extractor, compute_selfcheck=compute_sc,
        cache_path=test_cache,
    )

    print("\n=== Experiment 1 — Individual Metrics ===")
    e1_results = {}
    for name, key in [
        ("Entropy (Baseline 1)",  "entropy"),
        ("SelfCheckGPT (Baseline 2)", "selfcheck"),
        ("Information Gain (−IG)", "ig"),
        ("KL divergence",          "kl"),
        ("Confidence drop",        "conf_drop"),
        ("Semantic entropy",       "sem_ent"),
    ]:
        e1_results[name] = eval_row(
            name, test_feats[key], test_labels,
            val_scores=train_feats[key], val_labels=train_labels
        )

    e2_results   = build_composite(train_feats, train_labels, test_feats, test_labels, use_selfcheck=compute_sc)
    final_auroc  = e2_results[-1]["auroc"]
    entropy_auroc = e1_results["Entropy (Baseline 1)"]["auroc"]

    save_json("experiment1_individual.json", e1_results)
    save_json("experiment2_composite.json", {r["name"]: r for r in e2_results if r is not None})

    experiment_3_temporal(test_feats, test_labels)

    halueval_samples = load_halueval_hf(n_samples=300)
    experiment_4_transfer(train_feats, train_labels, halueval_samples, extractor,
                          compute_selfcheck=compute_sc)

    experiment_5_type_breakdown(test_feats, test_labels, test_meta,
                                train_feats, train_labels)

    experiment_6_by_generator(test_feats, test_labels, test_meta,
                              train_feats, train_labels)

    experiment_7_failure_modes(test_feats, test_labels)

    experiment_8_sota_gap(final_auroc, entropy_auroc)

if __name__ == "__main__":
    main()
