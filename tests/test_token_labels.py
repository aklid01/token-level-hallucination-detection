import numpy as np
from halludet.data.tokens import build_token_labels

class MockTokenizer:
    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        words = text.split()
        offsets = []
        current = 0
        for w in words:
            start = text.find(w, current)
            end = start + len(w)
            offsets.append((start, end))
            current = end
        return {"offset_mapping": offsets}

def test_build_token_labels():
    tokenizer = MockTokenizer()
    sample = {
        "response": "hello world",
        "labels": [{"start": 6, "end": 11, "type": "contradictory"}],
    }
    labels = build_token_labels(sample, tokenizer)
    assert np.array_equal(labels, np.array([0, 1]))
