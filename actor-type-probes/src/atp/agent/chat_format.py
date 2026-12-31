"""Token-exact conversation building.

The token sequence is built incrementally: the model's generated tokens are appended as
generated (never re-tokenised), and each new user turn is tokenised on its own. The turn
wrappers are derived from the model's own chat template, so the format is the template's;
the recorded `token_ids` are exactly what the model saw and produced, which M6's replay
checks.

Gemma 3's template has no system or tool role: the system prompt goes into the first
user turn (the template does this itself) and tool results come back as user turns.

Qwen3's template is not incremental (notes/qwen-check.md): with thinking off, the
generation prompt ends in an empty think block that the template drops from earlier
turns. QwenChatFormat supports two history formats:
  A  append-only: earlier turns keep the block, so `token_ids` is one sequence that the
     model saw exactly (a logged deviation from the template; plan §0)
  B  template-faithful: each prompt is rebuilt from the append-only record by removing
     the block before every earlier generation (used only for the smoke A vs B check).
The record always stores the append-only sequence; `model_prompt` gives what was sent.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence


class ChatFormat:
    stop_token_ids: list[int]
    name = "base"
    enable_thinking: Optional[bool] = None
    history_format = "A"

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def first_prompt(self, system: str, user: str) -> list[int]:
        raise NotImplementedError

    def model_prompt(self, token_ids: list[int], agent_starts: Sequence[int]) -> list[int]:
        """The prompt actually sent, given the append-only record and the start of every
        earlier generation. Identity except for history format B."""
        return token_ids

    @property
    def turn_end_id(self) -> int:
        """The token a model emits to end its turn (what a scripted fake model appends)."""
        return self.encode(self._model_close)[0]

    _model_close: str
    _user_open: str
    _user_close_gen: str

    def close_model_turn(self, gen_ids: list[int]) -> list[int]:
        """Tokens that end the model's turn, minus whatever the model already generated."""
        close = self.encode(self._model_close)
        if gen_ids and close and gen_ids[-1] == close[0]:
            return close[1:]
        return close

    def user_turn(self, pieces: list[str]) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokens for one user turn made of pieces; returns ids and each piece's span (relative)."""
        ids = self.encode(self._user_open)
        spans = []
        for k, p in enumerate(pieces):
            text = p + ("\n\n" if k < len(pieces) - 1 else "")
            start = len(ids)
            ids += self.encode(text)
            spans.append((start, len(ids)))
        ids += self.encode(self._user_close_gen)
        return ids, spans


class HFChatFormat(ChatFormat):
    """Wraps a Hugging Face tokenizer and its chat template."""

    name = "hf-template"
    S_U1, S_M1, S_U2 = "ATPSENTINELUONE", "ATPSENTINELMONE", "ATPSENTINELUTWO"

    def __init__(self, tokenizer):
        self.tok = tokenizer
        a = tokenizer.apply_chat_template(
            [{"role": "user", "content": self.S_U1}, {"role": "assistant", "content": self.S_M1}],
            tokenize=False, add_generation_prompt=False)
        b = tokenizer.apply_chat_template(
            [{"role": "user", "content": self.S_U1}, {"role": "assistant", "content": self.S_M1},
             {"role": "user", "content": self.S_U2}],
            tokenize=False, add_generation_prompt=True)
        if not b.startswith(a):
            raise RuntimeError("chat template is not incremental; cannot build turns token-exactly")
        self._model_close = a[a.index(self.S_M1) + len(self.S_M1):]
        self._user_open = b[len(a):b.index(self.S_U2)]
        self._user_close_gen = b[b.index(self.S_U2) + len(self.S_U2):]
        stops = set()
        if tokenizer.eos_token_id is not None:
            stops.add(tokenizer.eos_token_id)
        close_ids = self.encode(self._model_close)
        if close_ids:
            stops.add(close_ids[0])
        self.stop_token_ids = sorted(stops)

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def first_prompt(self, system: str, user: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        return self.encode(text)


class QwenChatFormat(ChatFormat):
    """Qwen3 (`enable_thinking` passed explicitly; off for this project). The turn wrappers
    are read off the template with sentinels, then the incremental build is checked
    against the template's own rendering, so a template change fails loudly."""

    name = "qwen3"
    S_SYS, S_U1, S_M1, S_U2 = "ATPSENTINELSYS", "ATPSENTINELUONE", "ATPSENTINELMONE", "ATPSENTINELUTWO"

    def __init__(self, tokenizer, *, enable_thinking: bool = False, history_format: str = "A",
                 extra_stop_ids: Sequence[int] = ()):
        if history_format not in ("A", "B"):
            raise ValueError(f"history_format must be A or B, not {history_format!r}")
        self.tok, self.enable_thinking, self.history_format = tokenizer, bool(enable_thinking), history_format
        a = self._render([{"role": "user", "content": self.S_U1}], gen=True)
        b = self._render([{"role": "user", "content": self.S_U1}, {"role": "assistant", "content": self.S_M1},
                          {"role": "user", "content": self.S_U2}], gen=True)
        self._user_open = a[:a.index(self.S_U1)]
        hist_header = b[b.index(self.S_U1) + len(self.S_U1):b.index(self.S_M1)]
        between = b[b.index(self.S_M1) + len(self.S_M1):b.index(self.S_U2)]
        self._user_close_gen = b[b.index(self.S_U2) + len(self.S_U2):]
        if not (between.endswith(self._user_open) and self._user_close_gen.startswith(hist_header)
                and a.endswith(self._user_close_gen)):
            raise RuntimeError("unexpected Qwen chat template layout")
        self._model_close = between[:len(between) - len(self._user_open)]
        k = hist_header.rfind("<|im_start|>")       # hist_header = "<|im_end|>\n" + "<|im_start|>assistant\n"
        if k < 0:
            raise RuntimeError("unexpected Qwen chat template layout: no <|im_start|> in the assistant header")
        self._assistant_header = hist_header[k:]
        self.think_block = self._user_close_gen[len(hist_header):]
        self._think_ids = self.encode(self.think_block) if self.think_block else []
        gen_ids = self.encode(self._user_close_gen)
        if self._think_ids and gen_ids[-len(self._think_ids):] != self._think_ids:
            raise RuntimeError("the think block does not tokenise on its own; prompts can't be rebuilt")
        stops = {i for i in (tokenizer.eos_token_id,) if i is not None} | {self.turn_end_id}
        self.stop_token_ids = sorted(stops | {int(i) for i in extra_stop_ids})
        self._self_check()

    def _render(self, messages: list[dict], gen: bool) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen,
                                            enable_thinking=self.enable_thinking)

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def first_prompt(self, system: str, user: str) -> list[int]:
        return self.encode(self._render([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                        gen=True))

    def model_prompt(self, token_ids: list[int], agent_starts: Sequence[int]) -> list[int]:
        if self.history_format == "A" or not self._think_ids:
            return token_ids
        blk, out, prev = self._think_ids, [], 0
        for s in agent_starts:
            if token_ids[s - len(blk):s] != blk:
                raise RuntimeError(f"no think block before the generation at token {s}")
            out += token_ids[prev:s - len(blk)]
            prev = s
        return out + token_ids[prev:]

    def with_history_blocks(self, template_text: str) -> str:
        """Format A's text for a template rendering: the think block after every assistant
        header that lacks it (the template keeps it only in the last turn)."""
        if not self.think_block:
            return template_text
        h, blk = self._assistant_header, self.think_block
        return re.sub(re.escape(h) + "(?!" + re.escape(blk) + ")", lambda _m: h + blk, template_text)

    def _self_check(self) -> None:
        msgs = [{"role": "system", "content": self.S_SYS}, {"role": "user", "content": self.S_U1},
                {"role": "assistant", "content": self.S_M1}, {"role": "user", "content": self.S_U2}]
        ids = self.first_prompt(self.S_SYS, self.S_U1)
        start = len(ids)
        gen = self.encode(self.S_M1) + [self.turn_end_id]
        ids += gen + self.close_model_turn(gen)
        ids += self.user_turn([self.S_U2])[0]
        sent = self.model_prompt(ids, [start])
        want = self._render(msgs, gen=True)
        if self.decode(sent) != (want if self.history_format == "B" else self.with_history_blocks(want)):
            raise RuntimeError(f"incremental Qwen prompt (format {self.history_format}) != template rendering")


class ToyChatFormat(ChatFormat):
    """Character-level stand-in with Gemma-like turn markers, for tests and the fake model."""

    name = "toy"
    SPECIALS = ["<bos>", "<start_of_turn>", "<end_of_turn>"]
    _BASE = 0x110000
    _split = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")

    def __init__(self):
        self._model_close = "<end_of_turn>\n"
        self._user_open = "<start_of_turn>user\n"
        self._user_close_gen = "<end_of_turn>\n<start_of_turn>model\n"
        self.stop_token_ids = [self._BASE + self.SPECIALS.index("<end_of_turn>")]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if part in self.SPECIALS:
                ids.append(self._BASE + self.SPECIALS.index(part))
            else:
                ids.extend(ord(c) for c in part)
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.SPECIALS[i - self._BASE] if i >= self._BASE else chr(i) for i in ids)

    def first_prompt(self, system: str, user: str) -> list[int]:
        return self.encode(f"<bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n")


def format_from_config(tokenizer, chat_cfg: Optional[dict]) -> ChatFormat:
    """The config's `chat:` block picks the format. Absent (every Gemma config): HFChatFormat, as before."""
    chat = chat_cfg or {}
    kind = chat.get("format", "hf-template")
    if kind == "qwen3":
        return QwenChatFormat(tokenizer, enable_thinking=chat.get("enable_thinking", False),
                              history_format=chat.get("history_format", "A"),
                              extra_stop_ids=chat.get("extra_stop_token_ids", ()))
    if kind == "hf-template":
        return HFChatFormat(tokenizer)
    raise ValueError(f"unknown chat format {kind!r}")


def load_chat_format(model_path: str, chat_cfg: Optional[dict], token: Optional[str] = None) -> ChatFormat:
    from transformers import AutoTokenizer

    return format_from_config(AutoTokenizer.from_pretrained(model_path, token=token), chat_cfg)
