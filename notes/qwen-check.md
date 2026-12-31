# Qwen3-8B tokenizer and chat-template check

21 Dec 2026. CPU only: no weights, no GPU, no repo code changed.

**What was checked:** every ❓ in `notes/gap-audit.md` that a tokenizer, config or model card can settle, plus anything new the checks turned up.

**Setup**
- `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Files downloaded: tokenizer, config, `generation_config.json`, the safetensors index and `README.md` (the model card).
- The checks ran the repo's own `HFChatFormat` and `parse_action`, loaded by file path from `actor-type-probes/src`. The files were read, not modified.
- `transformers` 5.27.1 and 4.51.0 give **identical results** apart from the tokenizer class name (`Qwen2Tokenizer` vs `Qwen2TokenizerFast`). 4.50.3 was used only for the version-floor test.

**The script and its raw output** were scratch files and are not in this repository.

**Marks**
- **✔** confirmed on the real tokenizer, config or model card
- **✘** the audit's expectation was wrong
- **❓** still open: needs a GPU run or vLLM itself
- **🆕** not in the audit; found by these checks

---

## 1. Results against the audit's ❓ items

| # | Audit claim (section) | Result | Evidence |
|---|---|---|---|
| 1 | Qwen3's template is not incremental, so `HFChatFormat.__init__` raises (§2.1) | ✔ | Raises `RuntimeError: chat template is not incremental` with `enable_thinking` unset, `True` and `False`. Cause: with no user turn after it, the last assistant turn is rendered as `<\|im_start\|>assistant\n<think>\n\n</think>\n\n{content}<\|im_end\|>\n`. Once another user turn follows, the empty block is dropped. |
| 2 | Wrappers: user open `<\|im_start\|>user\n`; user close + generation prompt `<\|im_end\|>\n<\|im_start\|>assistant\n`; model close `<\|im_end\|>\n` (§2.1) | ✔ | A 3-turn conversation built incrementally with these wrappers matches the template's own render exactly, **except** for the empty think blocks in earlier turns (row 4). Encoding the pieces separately gives the same ids as encoding the joined text, so there is no merge across the boundaries in the tested conversation. |
| 3 | `enable_thinking=False` appends `<think>\n\n</think>\n\n` to the generation prompt (§2.1) | ✔ | The prompt ends `…<\|im_start\|>assistant\n<think>\n\n</think>\n\n`. Unset or `True` gives no block, which means thinking on. The block is 4 tokens: `<think>`=151667, `\n\n`, `</think>`=151668, `\n\n`. |
| 4 | Qwen's template removes earlier turns' reasoning from the context (§2.1) | ✔ | The template has `last_query_index` and `reasoning_content` logic. The model card, Best Practices 4: "the historical model output should only include the final output part". In thinking-off mode the only thing removed is the **4-token empty block** of each earlier turn. An append-only transcript keeps it. Check: the incremental prompt at turn 3 equals the template's prompt once those two history blocks are deleted. |
| 5 | `<think>` is a non-special added token, so `skip_special_tokens=True` keeps it in the text (§2.2) | ✔ (HF decode) / ❓ (vLLM) | Each of `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` is a single added token with `special=False`, not in `all_special_ids`. HF `decode(..., skip_special_tokens=True)` keeps `<think>…</think>` and drops `<\|im_end\|>`. vLLM's own detokenizer was not run. |
| 6 | `parse_action` fails on Qwen output that starts with `<think>` (§2.2) | ✔ | Plain JSON (thinking off; the block is in the prompt, not the output): **OK**. `<think>…</think>` + JSON: ParseError. Empty block + JSON: ParseError. Native `<tool_call>{…}</tool_call>`: ParseError. With thinking off the parser works unchanged, as long as the model doesn't emit `<tool_call>`. Measure that in the pilot. |
| 7 | `transformers` must be ≥ 4.51 (§2.4) | ✔ | 4.50.3: `AutoConfig` fails ("model type `qwen3` … does not recognize this architecture") and `Qwen3ForCausalLM` can't be imported. The **tokenizer and chat template do load**, so generation through vLLM would work, but M6 capture would not. 4.51.0: everything loads. `config.json` says `transformers_version: 4.51.0`, and the model card says the same. |
| 8 | Pin a vLLM version that supports Qwen3 (§2.4) | ✔ floor / ❓ pin | Model card: "`vllm>=0.8.5`". Which pinned version works with our token-id prompts and `return_token_ids` is not tested. |
| 9 | 36 layers, hidden size 4,096, full attention everywhere (§2.5) | ✔ | `num_hidden_layers` 36; `hidden_size` 4096; `use_sliding_window` false; `sliding_window` null; `max_window_layers` 36. Also: 32 query heads, **8 KV heads (GQA)**, `head_dim` 128, `intermediate_size` 12,288, untied embeddings, `vocab_size` 151,936, `max_position_embeddings` 40,960. The model card gives **32,768 native context**, and YaRN only beyond that. |
| 10 | Bf16 weights about 16 GB, so it runs on the L4 (§0) | ✔ size / ❓ fit, at risk | The index reports `total_size` = 16.38 GB (15.26 GiB). KV cache = 2 × 36 layers × 8 heads × 128 × 2 B = **144 KiB per token**, so one 32,768-token sequence needs **4.50 GiB**. L4: 22.5 GiB × 0.90 − 15.26 GiB of weights − about 1.5 GiB of runtime overhead (my guess) ≈ 3.5 GiB of KV ≈ 25k tokens. **That is less than one 32k sequence**, so vLLM may refuse to start with `max_model_len 32768` at 0.90 utilisation. It needs 0.95, a shorter `max_model_len`, or fp8. Even then it is about one full-length sequence at a time. Arithmetic only; a GPU start settles it. |
| 11 | Activation storage about 98 KB per step (§2.5) | ✔ | 2 vectors × 6 layers × 4,096 × 2 B = 98,304 B = 96 KiB. |

## 2. New findings 🆕

1. **`first_prompt` would silently run thinking ON.** `HFChatFormat.first_prompt` calls `apply_chat_template` without `enable_thinking`. The template's default is thinking on (no empty block). A Qwen format must pass `enable_thinking` explicitly, and the run record should store it (gap-audit §4).
2. **The stop set would miss `<|endoftext|>`.** `HFChatFormat` builds stops from `eos_token_id` (151645, `<|im_end|>`) plus the first model-close token (also 151645), giving `[151645]`. `generation_config.json` lists `eos_token_id: [151645, 151643]`. Add 151643 explicitly. Whether vLLM adds the generation-config EOS ids on its own is ❓.
3. **`close_model_turn` is correct for Qwen.** `encode("<|im_end|>\n")` = `[151645, 198]`. If vLLM returns the stop id in `token_ids`, only `198` is appended; if not, both are. Either way the transcript is right. ❓ Which case happens is untested; it matters only for `token_span` bookkeeping, not correctness.
4. **Sampling defaults may already be applied without being recorded.** `generation_config.json` sets `temperature 0.6, top_p 0.95, top_k 20` (the thinking-mode values). vLLM's `--generation-config` defaults to `"auto"`, which loads the model's generation config (vLLM engine-args docs ✔). The docs don't say whether this fills `top_k` into requests that omit it ❓.
   - If it does, our requests (which set temperature and top_p only) already run with `top_k=20` on Qwen.
   - The **M2 Gemma runs may likewise have used Gemma's own `top_k`**, which `RunRecord.sampling` doesn't record.
   - **Fix, either way:** send `top_k` and `min_p` explicitly and record them. Check the M2 vLLM server log for a line about default sampling parameters, to learn what Gemma ran with.
5. **Recommended thinking-off sampling** (model card): temperature 0.7, top-p 0.8, top-k 20, min-p 0. These are Jia's thinking-off values too, plus `min_p` = 0, which Jia doesn't state. Optional `presence_penalty` 0–2 against repetition; neither the paper nor our spec uses it.
6. **No BOS token** (`bos_token` is None). `first_prompt` adds none, which is correct, and the system role renders as `<|im_start|>system\n…<|im_end|>\n`.

## 3. The one decision this raises: history format (thinking off)

| | A. Append-only (keep the empty block in earlier turns) | B. Template-faithful (drop it from earlier turns) |
|---|---|---|
| Matches Qwen's template and the model card's best practice | No: 4 extra tokens per earlier turn | Yes |
| Matches Jia | Unknown. Jia says prompts are "rendered in their own chat templates" but doesn't describe history, so B is the likelier reading. | Likely |
| `token_ids` stays one append-only sequence | Yes | No: the prompt at step k is not a prefix of the prompt at step k+1 |
| M6 capture | **One forward pass per run** gives exact activations for every step | One pass per step, or a shared-prefix pass plus a per-step tail with KV-cache reuse. More code, and more GPU time. |
| Branching prefix | `token_ids[:span_start(k)]` as today | Rebuild the step-k prompt from the record with a deterministic rule |
| Harness change | Qwen wrappers only | Wrappers, plus a prompt rebuild in `loop.py`, plus per-step prompt reconstruction in replay |

The plan (`plan/m3-method-repro.md`) asks you to choose.
