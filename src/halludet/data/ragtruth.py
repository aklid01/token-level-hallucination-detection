import json
from datasets import load_dataset

def load_ragtruth_hf(split: str = "test"):
    print(f"Downloading RAGTruth ({split} split) from HuggingFace...")
    try:
        ds = load_dataset("blue-guardrails/ragtruth-plus-plus", split=split)
    except Exception:
        ds = load_dataset("leobianco/ragtruth", split=split)

    samples = []
    for row in ds:
        labels = row.get("labels", [])
        if isinstance(labels, str):
            labels = json.loads(labels)

        passage  = row.get("passage")  or row.get("source_info") or row.get("context")  or ""
        response = row.get("response") or row.get("model_response") or row.get("output") or ""
        generator = row.get("generator") or row.get("model") or "unknown"

        samples.append({
            "passage":   passage,
            "question":  row.get("question", ""),
            "response":  response,
            "labels":    labels,
            "generator": generator,
        })

    print(f"  Loaded {len(samples)} samples.")
    return samples
