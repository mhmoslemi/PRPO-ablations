"""Offline launch and resume checks. No CUDA, models or evaluators required."""

import json
from pathlib import Path
import sys

import pytest

from generation.gen_workers import _vllm_engine_kwargs, coder_engine_options
from models.coder_profiles import _coder_vllm_persistent_workers
from runtime import configuration, gpu_runtime, hardware_profiles
from runtime import run_b300_suite, run_seed_suite


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
QWEN = "Qwen/Qwen3-8B"


@pytest.fixture
def launch(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware_profiles, "MODEL_DIRS", (tmp_path,))
    monkeypatch.setattr(configuration, "_isolated_evaluation_cpu_ids", lambda *args: list(range(128)))
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)

    def resolve(*args, gpus="4", preset="ac1", model=QWEN):
        monkeypatch.setenv("AVAILABLE_GPUS", gpus)
        memory = {i: gpu_runtime.GPUMemory(i, "NVIDIA B200", 178, 176) for i in map(int, gpus.split(","))}
        monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: memory)
        command = ["orchestrator.py", "--config", str(CONFIGS / f"{preset}.yaml"),
                   "--hardware-profile", "B200_full_ram", "--evaluation-backend", "local"]
        if model:
            command.extend(["--coder-model-name", model])
        monkeypatch.setattr(sys, "argv", [*command, *args])
        return configuration.load_config()

    return resolve


@pytest.mark.parametrize("preset", sorted(p.stem for p in CONFIGS.glob("*.yaml")))
def test_one_b200_per_preset(launch, preset):
    cfg, _ = launch(preset=preset)
    assert cfg.coder_model_profile == "qwen3-8b"
    assert cfg.backend == "hf" and cfg.generation_backend == "vllm"
    assert not cfg.load_in_4bit and not cfg.vllm_enable_expert_parallel
    assert cfg.max_seq_length == cfg.max_new_tokens == 32768
    assert cfg.fused_long_attention and cfg.strict_exact_long_training
    assert not hasattr(cfg, "coder_reasoning_effort")
    assert not getattr(cfg, "gpt_oss_shared_lora", False)
    assert cfg.target_modules == ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj", "lm_head")
    assert (cfg.temperature, cfg.top_p, cfg.sampling_top_k, cfg.sampling_min_p) == (1, 1, 0, 0)
    assert cfg.num_gpus == cfg.num_training_gpus == 1
    assert cfg.training_gpu_ids == cfg.gpu_ids == "4"
    assert cfg.vllm_tensor_parallel_size == cfg.vllm_pipeline_parallel_size == 1
    if cfg.problem == "gpu_mode":
        assert cfg.evaluation_shares_generation and cfg.evaluation_gpu_id == 4
    if cfg.problem in {"ahc039", "ahc058"}:
        assert cfg.phase1_context == {"ahc039": 22000, "ahc058": 25000}[cfg.problem]


@pytest.mark.parametrize("gpus", ["2,4", "3,2,7,5", "0,1,2,3,4,5,6,7"])
def test_independent_replicas_and_dense_vllm_options(launch, gpus):
    cfg, _ = launch(gpus=gpus)
    assert cfg.training_gpu_ids == cfg.gpu_ids == gpus
    assert cfg.num_training_gpus == cfg.num_gpus == len(gpus.split(","))
    assert cfg.vllm_tensor_parallel_size == cfg.vllm_pipeline_parallel_size == 1
    assert cfg.gen_micro_batch == cfg.vllm_max_num_batched_tokens == 0
    assert cfg.vllm_sleep_level == 1 and _coder_vllm_persistent_workers(cfg) is None
    options = coder_engine_options(160, use_cuda_graphs=True, rollout_workers=cfg.num_gpus)
    engine = _vllm_engine_kwargs(
        cfg.coder_model_name, cfg.max_seq_length, cfg.load_in_4bit, cfg.lora_rank,
        cfg.vllm_gpu_memory_utilization, hardware_profile=cfg.hardware_profile,
        engine_options=options, enable_sleep_mode=True)
    assert engine["dtype"] == "bfloat16" and engine["enable_lora"]
    assert engine["max_lora_rank"] == 32 and engine["enable_sleep_mode"]
    assert engine["generation_config"] == "vllm"
    assert engine["attention_config"]["backend"] == "FLASH_ATTN"
    assert engine["compilation_config"]["cudagraph_capture_sizes"][-1] == 160 // cfg.num_gpus + 8
    assert not {"worker_cls", "enable_moe_shared_loras", "quantization"} & engine.keys()


@pytest.mark.parametrize("mode", ["entropic", "hinge", "hinge2"])
def test_resume_hub_id_as_local_on_one_gpu(launch, tmp_path, mode):
    _, saved = launch("--advantage-mode", mode, gpus="0,1")
    (tmp_path / "config.json").write_text(json.dumps(saved))
    local = tmp_path / "Qwen3-8B"
    local.mkdir()
    cfg, _ = launch("--resume", str(tmp_path), model=None)
    assert cfg.coder_model_name == str(local)
    assert cfg.advantage_mode == mode and cfg.num_training_gpus == 1
    assert cfg.target_modules == saved["target_modules"]
    with pytest.raises(ValueError, match="same coder"):
        launch("--resume", str(tmp_path), model="openai/gpt-oss-120b")
    with pytest.raises(ValueError, match="lora_rank"):
        launch("--resume", str(tmp_path), "--lora-rank", "8")


def test_original_gpt_oss_preset_and_resume_guard(launch, tmp_path):
    cfg, saved = launch(model=None, gpus="0,1")
    assert cfg.coder_model_profile == "gpt-oss-120b" and cfg.gpt_oss_shared_lora
    assert cfg.backend == "unsloth" and cfg.coder_reasoning_effort == "high"
    assert _coder_vllm_persistent_workers(cfg) == 0
    (tmp_path / "config.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="same coder"):
        launch("--resume", str(tmp_path))


@pytest.mark.parametrize("args", [
    ("--backend", "unsloth"), ("--load-in-4bit",), ("--vllm-quantization", "fp8"),
    ("--no-context-short", "--max-seq-length", "131072"),
])
def test_incompatible_settings(launch, args):
    with pytest.raises(ValueError, match="Qwen3-8B"):
        launch(*args)


@pytest.fixture
def b200_host():
    return dict(allowed_cpus=list(range(256)), core_groups=[(i, i + 128) for i in range(128)],
                available_ram_gib=1100, inventory={
                    i: dict(name="NVIDIA B200", total_gib=178, free_gib=178) for i in range(8)})


def test_one_gpu_shared_launcher_and_resume(b200_host, tmp_path):
    args = run_b300_suite.parser().parse_args([
        "--host", "b200", "--tasks", "ac1", "--ac1-gpus", "6", "--workers", "80",
        "--worker-cpus", "1", "--ac1-memory-guard", "--coder-model-name", QWEN])
    plan = run_b300_suite.build_plan(args, **b200_host)
    job = plan["jobs"]["ac1"]
    assert plan["memory"]["model_reserve_per_run_gib"] == 64
    assert job["environment"]["AVAILABLE_GPUS"] == "6"
    assert job["command"][job["command"].index("--coder-model-name") + 1] == QWEN
    args.coder_model_name = None
    with pytest.raises(ValueError, match="requires exactly 2"):
        run_b300_suite.build_plan(args, **b200_host)
    args.ac1_gpus = "6,7"
    assert run_b300_suite.build_plan(args, **b200_host)["memory"]["model_reserve_per_run_gib"] == 320
    args.ac1_gpus = "6"
    (tmp_path / "config.json").write_text(json.dumps(dict(problem="ac1", coder_model_name=QWEN)))
    args.ac1_resume = str(tmp_path)
    job = run_b300_suite.build_plan(args, **b200_host)["jobs"]["ac1"]
    assert job["coder_model_name"] == QWEN
    assert job["command"][-2:] == ["--resume", str(tmp_path.resolve())]


def test_b200_shared_tasks_and_seed_sweep(b200_host):
    args = run_b300_suite.parser().parse_args([
        "--tasks", "erdos,ahc058", "--cpu-budget", "200", "--model-cores-per-run", "4",
        "--erdos-gpus", "6", "--ahc058-gpus", "7", "--host-reserve-gib", "2", "--coder-model-name", QWEN])
    plan = run_b300_suite.build_plan(args, **b200_host)
    tasks = plan["jobs"]
    for name, cpus in (("erdos", 2), ("ahc058", 1)):
        command = tasks[name]["command"]
        assert command[command.index("--eval-cpus") + 1] == str(cpus)
        assert plan["evaluator"]["task_configs"][name]["eval_cpus"] == cpus
    args = run_seed_suite.parser().parse_args([
        "--host", "b200", "--config", str(CONFIGS / "ac1.yaml"), "--runs", "hinge:1,hinge:2,hinge:3",
        "--gpus", "5,6,7", "--gpus-per-run", "1", "--standalone-models", "--workers", "80",
        "--worker-cpus", "1", "--ac1-memory-guard", "--host-reserve-gib", "2", "--coder-model-name", QWEN])
    plan = run_seed_suite.build_plan(args, **b200_host)
    assert plan["memory"]["model_reserve_per_run_gib"] == 64
    sweep = plan["jobs"]
    args.model_ram_reserve_gib = 96
    assert run_seed_suite.build_plan(args, **b200_host)["memory"]["model_reserve_per_run_gib"] == 96
    assert [job["gpu_ids"] for job in tasks.values()] == [[6], [7]]
    assert [job["gpu_ids"] for job in sweep.values()] == [[5], [6], [7]]
    for job in [*tasks.values(), *sweep.values()]:
        assert job["command"][job["command"].index("--coder-model-name") + 1] == QWEN
