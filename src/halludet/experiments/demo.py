import torch
import numpy as np
from halludet.config import DEVICE
from halludet.data.tokens import build_prompt
from halludet.metrics import (
    metric_entropy,
    metric_information_gain,
    metric_kl_divergence,
    metric_confidence_drop,
    metric_semantic_entropy,
)

def demo_on_unseen_input(
    passage: str, question: str, train_feats, train_labels, extractor
):
    print("\n=== LIVE DEMO — Unseen Evaluator Input ===")
    print(f"  Passage  : {passage[:120]}...")
    print(f"  Question : {question}")

    prefix     = build_prompt({"passage": passage, "question": question, "response": ""}, with_context=True)
    prefix_ids = extractor.tokenizer(prefix, return_tensors="pt")["input_ids"].to(DEVICE)
    with torch.no_grad():
        gen_ids = extractor.model.generate(
            prefix_ids,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=extractor.tokenizer.eos_token_id,
        )[0, prefix_ids.shape[1]:]
    response = extractor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(f"\n  Generated response:\n  {response}\n")

    sample = {
        "passage": passage, "question": question,
        "response": response, "labels": [], "generator": "demo",
    }

    P_ctx, P_no_ctx = extractor.get_distributions(sample)
    T = P_ctx.shape[0]

    ent = metric_entropy(P_ctx)
    ig  = -metric_information_gain(P_ctx, P_no_ctx)
    kl  = metric_kl_divergence(P_ctx, P_no_ctx)
    cd  = metric_confidence_drop(P_ctx)
    emb_for_sem = getattr(extractor, "_token_emb_norm_gpu", extractor._token_emb_norm)
    se  = metric_semantic_entropy(P_ctx, emb_for_sem)

    tokens     = extractor.tokenizer(response, add_special_tokens=False)["input_ids"]
    tok_strings = [extractor.tokenizer.decode([t]) for t in tokens[:T]]

    print(f"  {'Token':<22} {'Entropy':>8} {'-IG':>8} {'KL':>8} {'ConfDrop':>10} {'SemEnt':>8}")
    print("  " + "─" * 72)
    for i in range(min(T, len(tok_strings))):
        print(
            f"  {repr(tok_strings[i]):<22} {ent[i]:>8.4f} {ig[i]:>8.4f} "
            f"{kl[i]:>8.4f} {cd[i]:>10.4f} {se[i]:>8.4f}"
        )
