import numpy as np

def build_token_labels(sample: dict, tokenizer) -> np.ndarray:
    enc = tokenizer(
        sample["response"],
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = enc["offset_mapping"]
    labels  = np.zeros(len(offsets), dtype=int)

    for span in sample["labels"]:
        s, e = span["start"], span["end"]
        for i, (cs, ce) in enumerate(offsets):
            if cs >= s and ce <= e:
                labels[i] = 1

    return labels

def build_prompt(sample: dict, with_context: bool) -> str:
    q = sample["question"]
    p = sample["passage"]
    if with_context:
        return (f"Passage: {p}\nQuestion: {q}\nAnswer: " if q
                else f"Passage: {p}\nAnswer: ")
    return (f"Question: {q}\nAnswer: " if q else "Answer: ")
