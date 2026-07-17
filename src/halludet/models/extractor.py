import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from halludet.config import DEVICE, MODEL_NAME, MAX_LENGTH, EPS
from halludet.data.tokens import build_prompt

class ProbExtractor:
    def __init__(self, model_name: str = MODEL_NAME, device: str = DEVICE):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.model_max_length = MAX_LENGTH
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        if device != "cuda":
            self.model = self.model.to(device)

        with torch.no_grad():
            emb = self.model.get_input_embeddings().weight.detach().cpu().float()
            norms = emb.norm(dim=1, keepdim=True).clamp(min=EPS)
            self._token_emb_norm = (emb / norms).numpy()
        self._token_emb_norm_gpu = torch.from_numpy(self._token_emb_norm).to(self.device)

    @torch.no_grad()
    def _forward(self, prefix: str, response: str) -> torch.Tensor:
        full_text = prefix + response

        full_enc   = self.tokenizer(full_text, return_tensors="pt",
                                    truncation=True, max_length=MAX_LENGTH).to(self.device)
        prefix_enc = self.tokenizer(prefix,    return_tensors="pt",
                                    truncation=True, max_length=MAX_LENGTH).to(self.device)

        n_prefix = prefix_enc["input_ids"].shape[1]
        if n_prefix >= full_enc["input_ids"].shape[1]:
            return torch.zeros((1, self.tokenizer.vocab_size))

        out    = self.model(**full_enc)
        logits = out.logits[0, n_prefix - 1 : -1, :]
        probs  = torch.softmax(logits, dim=-1)
        return probs.cpu().float()

    def get_distributions(self, sample: dict):
        ctx_prefix   = build_prompt(sample, with_context=True)
        noctx_prefix = build_prompt(sample, with_context=False)
        P_ctx    = self._forward(ctx_prefix,   sample["response"])
        P_no_ctx = self._forward(noctx_prefix, sample["response"])
        return P_ctx, P_no_ctx
