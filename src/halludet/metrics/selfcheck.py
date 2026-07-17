import torch
import numpy as np
from halludet.config import DEVICE
from halludet.data.tokens import build_prompt

def selfcheck_score(
    sample: dict,
    extractor,
    n_samples: int = 3,
) -> np.ndarray:
    model     = extractor.model
    tokenizer = extractor.tokenizer
    prefix    = build_prompt(sample, with_context=True)
    prefix_ids = tokenizer(prefix, return_tensors="pt")["input_ids"].to(DEVICE)

    orig_ids = tokenizer(
        sample["response"], add_special_tokens=False
    )["input_ids"]
    T = len(orig_ids)
    if T == 0:
        return np.zeros(0)

    counts = np.zeros(T)
    for _ in range(n_samples):
        with torch.no_grad():
            gen = model.generate(
                prefix_ids,
                max_new_tokens=min(T + 20, 256),
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )[0, prefix_ids.shape[1]:]
        sample_token_set = set(gen.cpu().tolist())
        for i, tok in enumerate(orig_ids):
            if tok in sample_token_set:
                counts[i] += 1

    return 1.0 - (counts / n_samples)
