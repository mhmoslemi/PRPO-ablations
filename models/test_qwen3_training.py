"""CPU checks with randomly initialized Qwen3 weights and a local tokenizer."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="4.56")
peft = pytest.importorskip("peft")
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from models import model_backend
from models.coder_profiles import ATTENTION_MLP_AND_HEAD, _apply_coder_model_profile
from orchestrator import _load_adapter, _save_adapter
from training.fast_distributed import _fits_native_attention, broadcast_trainable_parameters, reduce_trainable_gradients
from training.trainers import compute_batched_token_logprobs, importance_sampling_loss


def test_rank_32_on_full_8b_shapes():
    # Shape-only construction checks every projection without allocating weights.
    config = Qwen3Config(
        vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, tie_word_embeddings=False)
    lora = peft.LoraConfig(r=32, lora_alpha=32, target_modules=list(ATTENTION_MLP_AND_HEAD),
                           task_type="CAUSAL_LM")
    with torch.device("meta"):
        model = peft.get_peft_model(Qwen3ForCausalLM(config), lora)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 92_286_976
    assert not model.get_input_embeddings().weight.requires_grad


def test_attention_packing_keeps_long_shared_prompts_and_splits_long_responses():
    def row(job, prompt):
        return dict(prompt_job_id=job, prompt_ids=torch.zeros(1, prompt, dtype=torch.long))

    assert _fits_native_attention([row(1, 100), row(2, 80)], 1024, 32)
    assert not _fits_native_attention([row(1, 100), row(2, 80)], 3000, 32)
    assert not _fits_native_attention([row(1, 100), row(1, 100)], 3000, 32)
    assert _fits_native_attention([row(1, 2800), row(1, 2800)], 3000, 32)


def test_one_gpu_keeps_gradients_without_collectives(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    model = torch.nn.Linear(5, 2)
    model.weight.grad = gradient = torch.ones_like(model.weight)
    broadcast_trainable_parameters(model)
    reduce_trainable_gradients(model)
    assert model.weight.grad is gradient
    assert torch.equal(model.bias.grad, torch.zeros_like(model.bias))


def test_cpu_update_and_adapter_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(model_backend, "_training_device_map", lambda cfg: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    path = tmp_path / "Qwen3-8B"
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_start|>": 2, "<|im_end|>": 3, "<think>": 4, "</think>": 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>")),
        pad_token="<pad>", unk_token="<unk>", eos_token="<|im_end|>",
        additional_special_tokens=["<think>", "</think>"])
    tokenizer.save_pretrained(path)
    config = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=1, head_dim=16, tie_word_embeddings=False,
        pad_token_id=0, bos_token_id=2, eos_token_id=3)
    Qwen3ForCausalLM(config).save_pretrained(path)
    settings = dict(coder_model_name=str(path), lora_rank=32, lora_alpha=32, lora_dropout=0.0)
    _apply_coder_model_profile(settings)
    backend = model_backend.HFBackend(SimpleNamespace(**settings))
    model, _ = backend.load()
    assert model.dtype == torch.bfloat16
    initial = _save_adapter(model, tmp_path, 0, directory_name="adapter_initial", base_policy=True)
    broadcast_trainable_parameters(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    examples = [dict(prompt_ids=torch.tensor([[2, 6, 7]]), response_ids=torch.tensor([response]))
                for response in ([4, 8, 5, 9, 3], [4, 5, 3])]
    scores = compute_batched_token_logprobs(model, examples, True, chunk=2)
    # Compare packed training scores against standalone full-logit forwards.
    with torch.no_grad():
        for example, score in zip(examples, scores):
            prompt, response = example["prompt_ids"], example["response_ids"]
            logits = model(torch.cat((prompt, response), dim=1), use_cache=False).logits
            logprobs = logits[0, prompt.shape[1] - 1:-1].float().log_softmax(-1)
            expected = logprobs.gather(1, response.T).flatten()
            torch.testing.assert_close(score, expected, atol=0.01, rtol=0)
    examples[0]["injected_token_span"] = (2, 3)
    losses = []
    for example, score, advantage in zip(examples, scores, (1.0, -0.5)):
        example.update(old_policy_logprobs=score.detach(), reference_logprobs=score.detach(),
                       reference_logprob_mean=0.0, advantage=advantage)
        loss, metrics = importance_sampling_loss(score, example, 0.1)
        assert metrics["kl_estimate"] == 0.0
        losses.append(loss)
    sum(losses).backward()
    reduce_trainable_gradients(model)
    gradients = {name.split(".lora_B.")[0].split(".")[-1] for name, p in model.named_parameters()
                 if ".lora_B." in name and p.grad is not None and p.grad.abs().max() > 0}
    assert gradients == set(ATTENTION_MLP_AND_HEAD)
    optimizer.step()
    updated = _save_adapter(model, tmp_path, 0)
    weights_path = Path(updated) / "adapter_model.safetensors"
    weights = load_file(weights_path)
    assert len(weights) == 2 * (7 * config.num_hidden_layers + 1)
    assert all(".lora_" in name for name in weights)
    _load_adapter(model, initial, announce=False)
    assert not model.get_output_embeddings().lora_B["default"].weight.any()
    _load_adapter(model, updated, announce=False)
    actual = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    torch.testing.assert_close(actual, weights, atol=0, rtol=0)
    save_file({key: value for key, value in weights.items() if "lm_head" not in key}, weights_path)
    with pytest.raises(ValueError, match="adapter targets"):
        _load_adapter(model, updated, announce=False)
