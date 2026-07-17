import os
import json
from datasets import load_dataset

def load_ragtruth_hf(split: str = "test"):
    print(f"Downloading RAGTruth ({split} split) from HuggingFace...")
    try:
        try:
            ds = load_dataset("blue-guardrails/ragtruth-plus-plus", split=split)
        except Exception:
            ds = load_dataset("leobianco/ragtruth", split=split)
    except Exception as e:
        print(f"  [WARN] Hugging Face load failed: {e}. Falling back to local offline sample...")
        local_path = os.path.join("data", "sample", "ragtruth.json")
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as f:
                return json.load(f)
        raise e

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
