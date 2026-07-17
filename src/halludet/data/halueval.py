from datasets import load_dataset

def load_halueval_hf(n_samples: int = 200):
    print("Downloading HaluEval (QA subset) from HuggingFace...")
    ds = load_dataset("pminervini/HaluEval", "qa", split="data")

    samples = []
    for row in list(ds)[: n_samples // 2]:
        passage  = row.get("knowledge", "")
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
