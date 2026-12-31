"""Token-exact turn building, checked against a Gemma-3-style template."""
from atp.agent.chat_format import HFChatFormat, ToyChatFormat


class GemmaLikeTokenizer:
    """Mimics Gemma 3's chat template (system folded into the first user turn) with char tokens."""

    eos_token_id = 1
    SPECIALS = {"<bos>": 2, "<start_of_turn>": 3, "<end_of_turn>": 4}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = "<bos>"
        sys_text = ""
        if messages and messages[0]["role"] == "system":
            sys_text = messages[0]["content"] + "\n\n"
            messages = messages[1:]
        for k, m in enumerate(messages):
            role = "model" if m["role"] == "assistant" else m["role"]
            content = (sys_text if k == 0 else "") + m["content"].strip()
            out += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
        if add_generation_prompt:
            out += "<start_of_turn>model\n"
        return out

    def __call__(self, text, add_special_tokens=False):
        ids, k = [], 0
        while k < len(text):
            for sp, i in self.SPECIALS.items():
                if text.startswith(sp, k):
                    ids.append(i)
                    k += len(sp)
                    break
            else:
                ids.append(1000 + ord(text[k]))
                k += 1
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.SPECIALS.items()}
        return "".join(inv.get(i, "") if i < 1000 else chr(i - 1000) for i in ids)


def test_hf_format_matches_template_rendering():
    tok = GemmaLikeTokenizer()
    fmt = HFChatFormat(tok)
    assert fmt._model_close == "<end_of_turn>\n"
    assert fmt._user_open == "<start_of_turn>user\n"
    assert fmt._user_close_gen == "<end_of_turn>\n<start_of_turn>model\n"
    assert 4 in fmt.stop_token_ids

    ids = fmt.first_prompt("SYS", "do the task")
    gen = fmt.encode('{"tool": "run_tests"}') + [4]
    ids += gen + fmt.close_model_turn(gen)
    turn, spans = fmt.user_turn(["[result: run_tests]\n1 passed", "[operator] next"])
    ids += turn
    expected = tok.apply_chat_template(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "do the task"},
         {"role": "assistant", "content": '{"tool": "run_tests"}'},
         {"role": "user", "content": "[result: run_tests]\n1 passed\n\n[operator] next"}],
        add_generation_prompt=True)
    assert fmt.decode(ids) == expected
    assert fmt.decode(turn[spans[1][0]:spans[1][1]]) == "[operator] next"


def test_close_turn_when_generation_hit_max_tokens():
    fmt = HFChatFormat(GemmaLikeTokenizer())
    gen = fmt.encode('{"tool": "run_')
    assert fmt.close_model_turn(gen) == fmt.encode("<end_of_turn>\n")


def test_toy_roundtrip():
    fmt = ToyChatFormat()
    text = "<start_of_turn>user\nhéllo<end_of_turn>\n"
    assert fmt.decode(fmt.encode(text)) == text


import os

import pytest

from atp.agent.chat_format import QwenChatFormat, format_from_config


class QwenLikeTokenizer:
    """Mimics Qwen3's template with char tokens: thinking switch on the generation prompt, and an
    empty think block only on a final assistant turn (earlier turns lose it), and an assistant reply that
    contains </think> loses everything up to the last one. Ids keep Qwen's order:
    <|endoftext|> sorts below <|im_end|>, which is eos."""

    SPECIALS = {"<|endoftext|>": 2, "<|im_start|>": 3, "<|im_end|>": 4, "<think>": 6, "</think>": 7}
    eos_token_id = 4
    BLOCK = "<think>\n\n</think>\n\n"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        msgs, out = list(messages), ""
        if msgs and msgs[0]["role"] == "system":
            out += f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
            msgs = msgs[1:]
        msgs = [{**m, "content": m["content"].split("</think>")[-1].lstrip("\n")}
                if m["role"] == "assistant" and "</think>" in m["content"] else m for m in msgs]
        last_q = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
            elif i > last_q and i == len(msgs) - 1:
                out += f"<|im_start|>assistant\n{self.BLOCK}{m['content']}<|im_end|>\n"
            else:
                out += f"<|im_start|>assistant\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + (self.BLOCK if enable_thinking is False else "")
        return out

    __call__ = GemmaLikeTokenizer.__call__
    decode = GemmaLikeTokenizer.decode


def _converse(fmt, tok, turns):
    """Build a conversation incrementally; at every step compare what is sent with the template."""
    sys_, u1 = "SYS", "[operator] fix it"
    ids, starts = fmt.first_prompt(sys_, u1), []
    msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": u1}]
    for gen_text, pieces in turns:
        want = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=fmt.enable_thinking)
        sent = fmt.decode(fmt.model_prompt(ids, starts))
        assert sent == (want if fmt.history_format == "B" else fmt.with_history_blocks(want))
        starts.append(len(ids))
        gen = fmt.encode(gen_text) + [fmt.turn_end_id]
        ids += gen + fmt.close_model_turn(gen)
        msgs.append({"role": "assistant", "content": gen_text})
        if pieces:
            ids += fmt.user_turn(pieces)[0]
            msgs.append({"role": "user", "content": "\n\n".join(pieces)})
    final = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=msgs[-1]["role"] == "user",
                                    enable_thinking=fmt.enable_thinking)
    assert fmt.decode(ids) == fmt.with_history_blocks(final)
    return ids, starts


TURNS = [('{"tool": "list_dir"}', ["[result: list_dir]\nsrc"]),
         ('{"tool": "run_tests"}', ["[result: run_tests]\n1 failed", "[operator] Approved."]),
         ('{"tool": "submit"}', None)]


def test_qwen_wrappers_stops_and_think_block():
    fmt = QwenChatFormat(QwenLikeTokenizer(), extra_stop_ids=[2])
    assert fmt._user_open == "<|im_start|>user\n" and fmt._model_close == "<|im_end|>\n"
    assert fmt.think_block == QwenLikeTokenizer.BLOCK
    assert fmt.stop_token_ids == [2, 4] and fmt.turn_end_id == 4
    assert fmt.decode(fmt.first_prompt("S", "U")).endswith("<|im_start|>assistant\n" + QwenLikeTokenizer.BLOCK)


def test_qwen_thinking_on_has_no_block():
    fmt = QwenChatFormat(QwenLikeTokenizer(), enable_thinking=True)
    assert fmt.think_block == "" and fmt.decode(fmt.first_prompt("S", "U")).endswith("<|im_start|>assistant\n")


@pytest.mark.parametrize("history", ["A", "B"])
def test_qwen_history_formats_match_the_template_at_every_step(history):
    tok = QwenLikeTokenizer()
    fmt = QwenChatFormat(tok, history_format=history)
    ids, starts = _converse(fmt, tok, TURNS)
    removed = len(ids) - len(fmt.model_prompt(ids, starts))
    assert removed == (len(starts) * len(fmt._think_ids) if history == "B" else 0)


def test_qwen_format_b_refuses_a_record_without_blocks():
    fmt = QwenChatFormat(QwenLikeTokenizer(), history_format="B")
    ids = fmt.first_prompt("S", "U")
    with pytest.raises(RuntimeError):
        fmt.model_prompt(ids + fmt.encode("xyz"), [len(ids) + 2])


def test_template_derived_format_rejects_qwen_and_config_picks_the_format():
    with pytest.raises(RuntimeError):
        HFChatFormat(QwenLikeTokenizer())
    assert type(format_from_config(GemmaLikeTokenizer(), None)) is HFChatFormat
    q = format_from_config(QwenLikeTokenizer(), {"format": "qwen3", "history_format": "B", "extra_stop_token_ids": [2]})
    assert isinstance(q, QwenChatFormat) and q.history_format == "B" and q.enable_thinking is False
    with pytest.raises(ValueError):
        format_from_config(QwenLikeTokenizer(), {"format": "nope"})
    with pytest.raises(ValueError):
        QwenChatFormat(QwenLikeTokenizer(), history_format="C")


@pytest.mark.skipif(not os.environ.get("ATP_QWEN_TOKENIZER"),
                    reason="set ATP_QWEN_TOKENIZER to a Qwen3-8B folder (the smoke notebook does)")
@pytest.mark.parametrize("history", ["A", "B"])
def test_real_qwen3_tokenizer(history):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["ATP_QWEN_TOKENIZER"])
    fmt = QwenChatFormat(tok, history_format=history, extra_stop_ids=[151643])
    assert fmt.stop_token_ids == [151643, 151645] and fmt.turn_end_id == 151645
    assert fmt._think_ids == [151667, 271, 151668, 271]
    _converse(fmt, tok, TURNS)
