import os
import json
from datasets import load_dataset

def load_halueval_hf(n_samples: int = 200):
    print("Downloading HaluEval (QA subset) from HuggingFace...")
    try:
        ds = load_dataset("pminervini/HaluEval", "qa", split="data")
        rows = list(ds)
    except Exception as e:
        print(f"  [WARN] Hugging Face load failed: {e}. Falling back to local offline sample...")
        local_path = os.path.join("data", "sample", "halueval.json")
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        else:
            raise e

    samples = []
    for row in rows[: n_samples // 2]:
        passage  = row.get("knowledge", "") or row.get("passage", "")
        question = row["question"]

        samples.append({
            "passage":   passage,
            "question":  question,
            "response":  row["right_answer"],
            "labels":    [],
            "generator": "halueval_correct",
        })
        samples.append({
            "passage":   passage,
            "question":  question,
            "response":  row["hallucinated_answer"],
            "labels":    [{"start": 0, "end": len(row["hallucinated_answer"]), "type": "fabricated"}],
            "generator": "halueval_hallucinated",
        })

    print(f"  Loaded {len(samples)} HaluEval samples (balanced).")
    return samples
