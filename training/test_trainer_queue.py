"""CPU regression checks for the B200 trainer's tensor handoff."""

import resource
from types import SimpleNamespace

import pytest

from training.trainers import ProcessDistributedTrainer, _raise_trainer_file_limit


@pytest.mark.parametrize("soft,hard,expected", [
    (1024, 1048576, 65536),
    (1024, 4096, 4096),
    (1048576, 1048576, None),
])
def test_trainer_file_limit(monkeypatch, soft, hard, expected):
    changes = []
    monkeypatch.setattr(resource, "getrlimit", lambda key: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda key, limits: changes.append((key, limits)))
    _raise_trainer_file_limit()
    assert changes == ([] if expected is None else [(resource.RLIMIT_NOFILE, (expected, hard))])


def test_one_gpu_keeps_rollout_tensors_in_process(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr("training.trainers._raise_trainer_file_limit", lambda: None)
    cfg = SimpleNamespace(training_gpu_ids="6", num_training_gpus=1, max_seq_length=32768)
    trainer = ProcessDistributedTrainer(cfg, tmp_path)
    try:
        prompt = torch.ones((1, 4), dtype=torch.long)
        examples = [
            dict(prompt_ids=prompt, response_ids=torch.zeros((1, 2), dtype=torch.long),
                 behavior_logprobs=torch.zeros(2), reference_logprobs=torch.zeros(2))
            for _ in range(512)
        ]
        ordered = trainer._queue_examples(examples, announce=False)
        for example in ordered:
            received = trainer._work_queue.get(timeout=2)
            assert received is example
            assert not received["response_ids"].is_shared()
        assert trainer._work_queue.get(timeout=2) is None
    finally:
        trainer._close_queues()
