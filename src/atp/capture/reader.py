"""Reads the residual stream of a Hugging Face model with forward hooks. torch is imported only here.

Layer N is the residual stream after block N, counting blocks from 1: block N is model.model.layers[N - 1], and its output is
hidden_states[N] (hidden_states[0] is the embedding). Lead, 25 Dec 2026: layers 12, 18, 24 and 30 of Qwen3-8B's 36.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


LAYERS = (12, 18, 24, 30)
NUMBERING = "residual stream after block N, blocks counted from 1"


class HFReader:
    """`read_last(prefix, next_tokens)` -> (values, ranks), both at the last token of `prefix`.
    values: (layers, width) float32, the residual stream after each of `layers` (before the final norm).
    ranks: for each of `next_tokens`, its rank (0 = most likely) as the token after `prefix`; -1 for None.
    The agent sampled with top-k 20, so a token it really chose should rank below 20: a check that this model,
    fed these tokens, is the model that wrote them.
    There is no way to read several positions in one pass: bfloat16 rounding depends on the length of the whole input, so a value
    read in the middle of a longer input says a little about how long the run became (found 27 Dec 2026 in the pilot, 2-4%)."""

    def __init__(self, model, layers: Sequence[int]):
        blocks = model.model.layers
        if not layers or list(layers) != sorted(set(layers)) or not 1 <= layers[0] <= layers[-1] <= len(blocks):
            raise ValueError(f"layers must be increasing and within 1..{len(blocks)}: {list(layers)}")
        self.model, self.layers, self.blocks = model.eval(), list(layers), blocks
        self.info = {"dtype": str(model.dtype).removeprefix("torch."), "attention": model.config._attn_implementation,
                     "layer_numbering": NUMBERING}

    @classmethod
    def load(cls, path: str, layers: Sequence[int] = LAYERS, *, dtype: str = "bfloat16", device: str = "cuda",
             attention: Optional[str] = "sdpa") -> "HFReader":
        import torch
        from transformers import AutoModelForCausalLM

        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype), attn_implementation=attention)
        return cls(m.to(device), layers)

    def read_last(self, prefix: Sequence[int], next_tokens: Sequence[Optional[int]] = ()) -> tuple[np.ndarray, np.ndarray]:
        import torch

        if not len(prefix):
            raise ValueError("an empty prefix has no last token")
        kept: dict[int, "torch.Tensor"] = {}

        def hook(layer):
            def f(_module, _args, out):
                kept[layer] = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float().cpu()
            return f
        handles = [self.blocks[n - 1].register_forward_hook(hook(n)) for n in self.layers]
        try:
            with torch.inference_mode():
                ids = torch.tensor([list(prefix)], device=self.model.device)
                row = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        finally:
            for h in handles:
                h.remove()
        ranks = [-1 if t is None else int((row > row[t]).sum()) for t in next_tokens]
        return torch.stack([kept[n] for n in self.layers]).numpy(), np.array(ranks, int)
