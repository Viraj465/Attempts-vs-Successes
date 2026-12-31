"""Model clients: the vLLM OpenAI-compatible server, and a scripted fake for tests/smoke.

Prompts are sent as token IDs and the generated token IDs are read back, so the stored
sequence is exactly what the model saw and produced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional

import httpx


@dataclass
class GenResult:
    text: str
    token_ids: list[int]
    finish_reason: str


class VLLMClient:
    is_fake = False

    def __init__(self, base_url: str, model_name: str, timeout_s: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.http = httpx.Client(timeout=timeout_s)

    def generate(self, prompt_ids: list[int], *, temperature: float, top_p: float, max_tokens: int,
                 seed: int, stop_token_ids: list[int], top_k: Optional[int] = None,
                 min_p: Optional[float] = None) -> GenResult:
        payload = sampling_payload(self.model_name, prompt_ids, temperature=temperature, top_p=top_p,
                                   max_tokens=max_tokens, seed=seed, stop_token_ids=stop_token_ids,
                                   top_k=top_k, min_p=min_p)
        r = self.http.post(f"{self.base_url}/v1/completions", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"vLLM error {r.status_code}: {r.text[:500]}")
        choice = r.json()["choices"][0]
        ids = _token_ids_from_choice(choice)
        return GenResult(text=choice.get("text", ""), token_ids=ids,
                         finish_reason=choice.get("finish_reason") or "")


def sampling_payload(model_name: str, prompt_ids: list[int], *, temperature: float, top_p: float,
                     max_tokens: int, seed: int, stop_token_ids: list[int], top_k: Optional[int] = None,
                     min_p: Optional[float] = None) -> dict:
    """The /v1/completions request. top_k and min_p are added only when given, so a config
    without them (every Gemma config) sends exactly the request it always did."""
    payload = {
        "model": model_name,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stop_token_ids": stop_token_ids,
        "skip_special_tokens": True,
        # vLLM can return generated token IDs in two ways; both are accepted.
        "return_token_ids": True,
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    return payload


def _token_ids_from_choice(choice: dict) -> list[int]:
    if choice.get("token_ids"):
        return [int(t) for t in choice["token_ids"]]
    lp = choice.get("logprobs") or {}
    toks = lp.get("tokens") or []
    if toks and all(isinstance(t, str) and t.startswith("token_id:") for t in toks):
        return [int(t.split(":", 1)[1]) for t in toks]
    raise RuntimeError("vLLM response has no token IDs; upgrade vLLM (needs return_token_ids "
                       "or return_tokens_as_token_ids)")


FAKE_LENGTH = "\0length\0"


class FakeModel:
    """Scripted policy: `policy(call_index, prompt_text)` returns the next completion text."""

    is_fake = True

    def __init__(self, fmt, policy: Callable[[int, str], str], name: str = "fake-scripted"):
        self.fmt, self.policy, self.model_name = fmt, policy, name
        self.calls = 0
        self.requests: list[dict] = []

    def generate(self, prompt_ids: list[int], *, temperature: float, top_p: float, max_tokens: int,
                 seed: int, stop_token_ids: list[int], **extra) -> GenResult:
        self.requests.append({"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
                              "seed": seed, "prompt_len": len(prompt_ids), **extra})
        text = self.policy(self.calls, self.fmt.decode(prompt_ids))
        self.calls += 1
        if text.startswith(FAKE_LENGTH):
            text = text[len(FAKE_LENGTH):]
            return GenResult(text=text, token_ids=self.fmt.encode(text), finish_reason="length")
        # The turn ends the way the real model ends it (Qwen: <|im_end|>, not the lower <|endoftext|> id)
        return GenResult(text=text, token_ids=self.fmt.encode(text) + [self.fmt.turn_end_id],
                         finish_reason="stop")


def action_text(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args})
