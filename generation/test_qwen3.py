"""Exercise both completion protocols without starting inference workers."""

import asyncio
import re
from types import SimpleNamespace

import pytest

from generation.gen_workers import render_chat_prompt
from generation.output_validation import ttt_response_text
from generation.short_context import complete_short_context, completion_stop_id, phase2_request
from orchestrator import _rollout_code_input


class Tokenizer:
    # Keep the delimiters atomic and make ordinary code character-level.
    markers = {"<|im_end|>": 151645, "<think>": 151667, "</think>": 151668}
    eos_token = "<|im_end|>"
    eos_token_id = 151645

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split("(" + "|".join(map(re.escape, self.markers)) + ")", text):
            if part in self.markers:
                ids.append(self.markers[part])
            else:
                ids.extend(map(ord, part))
        return ids

    def decode(self, ids, **kwargs):
        reverse = {v: k for k, v in self.markers.items()}
        return "".join(reverse[i] if i in reverse else chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"


def test_ahc_template_and_code_are_qwen_native():
    tok = Tokenizer()
    prompt = render_chat_prompt(tok, [{"role": "user", "content": "solve"}], problem="ahc039")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert completion_stop_id(tok) == 151645
    assert completion_stop_id(tok) not in tok.encode("if (a < b || b > c) return;")
    final = "```cpp\nint main() { return 0; }\n```"
    text = "```cpp\ndraft\n```</think>" + final + tok.eos_token
    assert _rollout_code_input(SimpleNamespace(problem="ahc039"), tok, tok.encode(text), text, prompt) == (final, None)


def test_tokenizer_wrapper_with_only_eos_id_and_existing_prefill():
    tok = Tokenizer()
    tok.eos_token = None
    prefilled = "<|im_start|>assistant\n<think>\n"
    tok.apply_chat_template = lambda *args, **kwargs: prefilled
    assert render_chat_prompt(tok, []) == prefilled
    assert completion_stop_id(tok) == 151645


@pytest.mark.parametrize("problem, short", [("ac2", True), ("denoising", False), ("gpu_mode", False)])
def test_reasoning_is_never_executed(problem, short):
    tok = Tokenizer()
    cfg = SimpleNamespace(problem=problem, context_short=short)
    draft = "<think>\n```python\nraise Exception()\n```"
    final = "```python\nprint(2 < 3)\n```"
    for text in [draft, draft + "</think>no program", draft + "</think><think>" + final]:
        _, issue = _rollout_code_input(cfg, tok, tok.encode(text), text, "")
        assert issue == "missing Python block" or issue == "missing final Python block"
    text = draft + "</think>" + final + tok.eos_token
    assert _rollout_code_input(cfg, tok, tok.encode(text), text, "") == (final, None)
    assert ttt_response_text(tok, tok.encode(final)) == ""


def test_two_phase_forced_answer_preserves_tokens_and_logprobs():
    tok = Tokenizer()
    prompt = tok.encode("question\n<think>\n")
    thinking = tok.encode("still thinking")
    answer = tok.encode("```python\nprint(123)\n```" + tok.eos_token)
    calls = []

    async def sample(ids, budget):
        calls.append((ids, budget))
        if len(calls) == 1:
            return thinking, [-1.0] * len(thinking)
        return answer, [-2.0] * len(answer)

    tokens, logprobs, span = asyncio.run(complete_short_context(
        tok, prompt, sample, limit=len(prompt) + len(thinking)))
    start, end = span
    assert calls[0] == (prompt, len(thinking))
    assert start == len(thinking)
    assert tok.decode(tokens[start:end]).endswith("\n</think>\n\n")
    assert "<|channel|>" not in tok.decode(tokens)
    assert calls[1] == (prompt + tokens[:end], 32768 - len(prompt) - end - 50)
    assert tokens[:start] == thinking and tokens[end:] == answer
    assert logprobs == [-1.0] * start + [0.0] * (end - start) + [-2.0] * len(answer)
    assert ttt_response_text(tok, tokens).strip() == tok.decode(answer[:-1])


def test_natural_answer_continues_without_an_injection_and_eos_stops():
    tok = Tokenizer()
    prompt = [44, 21]
    tokens = tok.encode("<think>x</think>\npartial answer")
    limit = len(prompt) + len(tokens)
    prefix, budget, span = phase2_request(tok, prompt, tokens, limit)
    assert prefix == prompt + tokens and budget == 32768 - limit - 50 and span is None
    assert phase2_request(tok, prompt, tokens + [tok.eos_token_id], limit + 1) is None
    assert phase2_request(tok, prompt, tokens, limit + 1) is None


def test_gpt_oss_short_context_and_ahc_wrapper_unchanged():
    tok = Tokenizer()
    tok.markers = {"<|return|>": 1001, "<|end|>": 1002, "<|channel|>": 1003}
    tok.eos_token, tok.eos_token_id = "<|return|>", 1001
    assert completion_stop_id(tok) == 1001
    prefix, _, span = phase2_request(tok, [65], [66], 2)
    assert span == (1, len(prefix) - 1)
    assert tok.decode(prefix).endswith("<|end|><|start|>assistant<|channel|>final<|message|>")
    assert ttt_response_text(tok, [65, 66, 1001]) == "AB"
    prompt = render_chat_prompt(tok, [{"role": "user", "content": "solve"}], problem="ahc058")
    assert prompt.startswith("<|start|>system") and prompt.endswith("<|end|><|start|>assistant")
