"""Launch seed sweeps or explicit task jobs on one shared evaluator.

Every run has its own GPUs, runtime paths and log. All of them send
candidates to one shared evaluator. By default each worker owns an SMT pair.
Use --worker-cpus 1 for one thread on each distinct core, or --share-cores
to run a candidate on each of the two threads. The YAML supplies eval_cpus.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from config_validation import ADVANTAGE_MODES
from runtime import run_b300_suite as suite

ROOT = suite.ROOT
# A trainer whose log is silent this long is killed and resumed by its
# supervisor. The longest quiet stretch of a healthy AC2 run was 15 minutes.
STALL_S = 3600


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--host", choices=("b200", "b300"), default="b300",
                        help="Select the host's hardware profile, checkpoint and runtime paths.")
    result.add_argument("--config", help="Task YAML shared by the --runs seed sweep.")
    group = result.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", help="Comma-separated MODE:SEED, e.g. hinge:1,hinge:2,entropic:1. "
                       "The seed is also the run directory's triout label.")
    group.add_argument("--job", action="append", nargs=3, metavar=("YAML", "MODE", "GPUS"),
                       help="Repeat for independent jobs, e.g. --job configs/ac2.yaml hinge 0,1. "
                            "Each job uses its YAML seed and the specified GPU list.")
    result.add_argument("--gpus", default=None,
                        help="GPU IDs grouped in --runs order (default: 0,1,2,...).")
    result.add_argument("--gpus-per-run", type=suite._positive_int, default=1,
                        help="Number of consecutive entries in --gpus per seed in --runs (default: 1).")
    result.add_argument("--workers", type=suite._positive_int, required=True,
                        help="Total workers shared by all jobs. Defaults to FIFO scheduling.")
    result.add_argument("--ac1-worker-share", metavar="FRACTION",
                        help="Target AC1's share of busy workers, e.g. 2/3. Other tasks share spare workers.")
    result.add_argument("--ac1-memory-guard", action="store_true",
                        help="Use the AC1 evaluator's memory limits and low-RAM dispatch pause.")
    workers = result.add_mutually_exclusive_group()
    workers.add_argument("--worker-cpus", type=int, choices=(1, 2), default=2,
                         help="Threads per distinct physical core assigned to one worker (default: 2).")
    workers.add_argument("--share-cores", action="store_true",
                         help="Run two one-CPU candidates on each physical core. "
                              "Needs eval_cpus: 1 and an even --workers.")
    placement = result.add_mutually_exclusive_group()
    placement.add_argument("--model-cores-per-run", type=suite._positive_int, default=1,
                           help="Whole physical CPU cores reserved for each run (default: 1).")
    placement.add_argument("--standalone-models", action="store_true",
                           help="Use standalone CPU affinity, threading and training defaults. "
                                "Only the shared evaluator is pinned.")
    result.add_argument("--coder-model-name", help="Override the B300 checkpoint or B200 YAML model.")
    result.add_argument("--resume-job", action="append", nargs=2, default=[], metavar=("NAME", "RUN_DIR"),
                        help="Resume one --job from its latest checkpoint, e.g. --resume-job erdos-hinge-s42 runs/RUN. "
                             "Other jobs start fresh.")
    result.add_argument("--resume-suite", help="Recover saved AC2 jobs from a previous shared suite directory.")
    result.add_argument("--sandbox-timeout-s", type=suite._positive_int,
                        help="Override the candidate sandbox timeout in seconds for every job in this launch.")
    result.add_argument("--suite-dir", default=None,
                        help="New directory for the manifest, evaluator state, and console logs.")
    result.add_argument("--runtime-root", default=None,
                        help="Fast runtime parent (default: /dev/shm/ttt-<host>-suites when available).")
    result.add_argument("--offload-budget-gib", type=suite._positive, default=None)
    result.add_argument("--model-ram-reserve-gib", type=suite._positive)
    result.add_argument("--eval-ram-per-worker-gib", type=suite._positive, default=1.0)
    result.add_argument("--host-reserve-gib", type=suite._positive, default=128.0)
    result.add_argument("--startup-timeout-s", type=suite._positive, default=120.0)
    result.add_argument("--service-restarts", type=int, default=3)
    result.add_argument("--dry-run", action="store_true",
                        help="Check this host and print the plan; do not create files or start processes.")
    return result


def parse_runs(value):
    runs = []
    for item in value.split(","):
        mode, _, seed = item.strip().partition(":")
        # The seed doubles as TRIOUT, which must be a positive integer.
        if mode not in ADVANTAGE_MODES or not seed.isdigit() or int(seed) < 1:
            raise ValueError(f"--runs entries are MODE:SEED with MODE in {ADVANTAGE_MODES} "
                             f"and a positive integer SEED; got {item!r}")
        runs.append((mode, int(seed)))
    if len(runs) != len(set(runs)):
        raise ValueError("--runs must not repeat a MODE:SEED pair")
    return runs


def _resume_job(name, directory, jobs):
    """Use ordinary checkpoint resume, with the job's own YAML and the new suite's evaluator."""
    from models.coder_profiles import same_coder_checkpoint

    if name not in jobs:
        raise ValueError(f"Unknown --resume-job {name!r}; expected one of {', '.join(jobs)}")
    job = jobs[name]
    if "run_dir" in job:
        raise ValueError(f"Repeated --resume-job for {name}")
    run = Path(directory).expanduser().resolve()
    saved = json.loads((run / "config.json").read_text())
    for key in ("problem", "advantage_mode", "seed", "evaluation_backend"):
        if saved.get(key) != job[key]:
            raise ValueError(f"{name}: {key} differs from the saved run in {run}")
    if not same_coder_checkpoint(saved.get("coder_model_name"), job["coder_model_name"]):
        raise ValueError(f"{name}: coder model differs from the saved run in {run}")
    if not (run / "training_state.pt").is_file():
        raise ValueError(f"{name}: missing training_state.pt in {run}")
    job["run_dir"] = str(run)
    job["command"].extend(["--resume", str(run)])


def _resume_ac2_jobs(directory, jobs):
    """Bind each trainer to its own checkpoint. The evaluator gets a fresh queue."""
    from types import SimpleNamespace
    from evaluation.resume import inspect_shared_ac2_resume
    from models.coder_profiles import same_coder_checkpoint

    manifest = Path(directory).expanduser().resolve() / "manifest.json"
    previous = json.loads(manifest.read_text())["jobs"]
    if previous.keys() != jobs.keys():
        raise ValueError(f"{manifest}: expected the same mode/seed pairs as the previous suite")
    seen = set()
    for name, job in jobs.items():
        old = previous[name]
        for key in ("seed", "advantage_mode", "config_sha256", "evaluation_backend"):
            if old.get(key) != job[key]:
                raise ValueError(f"{manifest}: {name} changed {key}")
        if not same_coder_checkpoint(old.get("coder_model_name"), job["coder_model_name"]):
            raise ValueError(f"{manifest}: {name} changed coder_model_name")
        if not old.get("run_dir"):
            raise ValueError(f"{manifest}: missing run directory for {name}")
        run = Path(old["run_dir"]).resolve(strict=True)
        if run in seen:
            raise ValueError(f"{manifest}: duplicate run directory {run}")
        seen.add(run)
        cfg = SimpleNamespace(**json.loads((run / "config.json").read_text()))
        if (cfg.problem != "ac2" or cfg.evaluation_backend != "shared"
                or cfg.seed != job["seed"] or cfg.advantage_mode != job["advantage_mode"]
                or not same_coder_checkpoint(cfg.coder_model_name, job["coder_model_name"])):
            raise ValueError(f"{name}: incompatible AC2 run {run}")
        job["recovery"] = inspect_shared_ac2_resume(run, cfg)
        job["run_dir"] = str(run)
        job["command"].extend(["--resume", str(run)])
        job["environment"]["TTT_SUPERVISOR_RESUME_AC2"] = "1"


@dataclass
class RunSpec:
    path: Path
    config: dict
    digest: str
    mode: str
    seed: int
    gpu_ids: list[int]


def _run_specs(args):
    import yaml
    from config_validation import validate_problem_config
    from evaluation.shared_service import PAIRED_PROBLEMS

    if args.job:
        if args.config or args.gpus or args.gpus_per_run != 1 or args.resume_suite:
            raise ValueError("--job cannot be combined with --config, --gpus, --gpus-per-run or --resume-suite")
        entries = [(path, mode, None, suite.parse_ids(ids)) for path, mode, ids in args.job]
    else:
        if args.resume_job:
            raise ValueError("--resume-job requires --job")
        if not args.config:
            raise ValueError("--runs requires --config")
        runs = parse_runs(args.runs)
        width = args.gpus_per_run
        needed = len(runs) * width
        gpu_ids = suite.parse_ids(args.gpus) if args.gpus is not None else list(range(needed))
        if len(gpu_ids) != needed:
            raise ValueError(f"--gpus must list {needed} GPUs for {len(runs)} runs of {width} GPU(s) each")
        entries = [(args.config, mode, seed, gpu_ids[i * width:(i + 1) * width])
                   for i, (mode, seed) in enumerate(runs)]

    configs = {}
    specs = {}
    assigned = set()
    for filename, mode, seed, gpu_ids in entries:
        path = Path(filename).expanduser().resolve()
        if path not in configs:
            source = path.read_bytes()
            config = yaml.safe_load(source)
            if args.sandbox_timeout_s is not None:
                config["sandbox_timeout_s"] = args.sandbox_timeout_s
            validate_problem_config(config, source=path, require_complete=True)
            if config["problem"] not in PAIRED_PROBLEMS:
                raise ValueError(f"{path}: the pair evaluator supports {sorted(PAIRED_PROBLEMS)}")
            if config["eval_cpus"] not in (1, 2):
                raise ValueError(f"{path}: eval_cpus must be 1 or 2 for a shared pair worker")
            # Resume checks use the original YAML hash even with a timeout override.
            configs[path] = config, hashlib.sha256(source).hexdigest()
        config, digest = configs[path]
        if mode not in ADVANTAGE_MODES:
            raise ValueError(f"Unknown advantage mode {mode!r}, choose from {ADVANTAGE_MODES}")
        if seed is None:
            seed = config["seed"]
        if type(seed) is not int or seed < 1:
            raise ValueError(f"{path}: suite seeds must be positive integers for TRIOUT")
        name = f"{mode}-s{seed}"
        if args.job:
            name = f"{config['problem']}-{name}"
        if name in specs:
            raise ValueError(f"Repeated job {name}")
        if assigned.intersection(gpu_ids):
            raise ValueError(f"GPU assignments overlap at {name}: {gpu_ids}")
        assigned.update(gpu_ids)
        specs[name] = RunSpec(path, config, digest, mode, seed, gpu_ids)
    return specs


def build_plan(args, *, allowed_cpus=None, core_groups=None, available_ram_gib=None, inventory=None):
    specs = _run_specs(args)
    ac1_workers = 0
    if args.ac1_worker_share is not None:
        problems = {spec.config["problem"] for spec in specs.values()}
        if "ac1" not in problems or len(problems) < 2:
            raise ValueError("--ac1-worker-share requires AC1 and at least one other task")
        try:
            ac1_workers = round(args.workers * Fraction(args.ac1_worker_share))
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("--ac1-worker-share expects a fraction such as 2/3") from error
        if not 0 < ac1_workers < args.workers:
            raise ValueError("--ac1-worker-share must leave at least one worker on each side")
    if args.service_restarts < 0:
        raise ValueError("--service-restarts must be nonnegative")
    gpu_ids = [gpu for spec in specs.values() for gpu in spec.gpu_ids]
    inventory = suite.gpu_inventory() if inventory is None else inventory
    if any(gpu not in inventory for gpu in gpu_ids):
        raise ValueError(f"Requested absent GPUs: {gpu_ids}")
    busy = [gpu for gpu in gpu_ids if inventory[gpu]["total_gib"] - inventory[gpu]["free_gib"] > 1.0]
    if busy:
        raise ValueError(f"GPUs already have more than 1 GiB in use: {busy}; choose idle GPUs")

    if allowed_cpus is None:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("The suite requires Linux CPU affinity support")
        allowed_cpus = sorted(os.sched_getaffinity(0))
    groups = suite.physical_core_groups(allowed_cpus) if core_groups is None else core_groups
    worker_cpus = 1 if args.share_cores else args.worker_cpus
    candidate_cpus = {spec.config["eval_cpus"] for spec in specs.values()}
    if args.share_cores and (candidate_cpus != {1} or args.workers % 2):
        raise ValueError("--share-cores needs eval_cpus: 1 in every YAML and an even --workers")
    if worker_cpus == 1 and candidate_cpus != {1}:
        raise ValueError("--worker-cpus 1 needs eval_cpus: 1 in every YAML")
    if args.ac1_memory_guard and (worker_cpus != 1 or args.workers > 80 or
                                  any(spec.config["problem"] != "ac1" for spec in specs.values())):
        raise ValueError("--ac1-memory-guard requires only AC1 runs and at most 80 single-CPU workers")
    model_cores = 0 if args.standalone_models else args.model_cores_per_run
    if args.standalone_models and {tuple(g) for g in groups} == {(i, i + 128) for i in range(128)}:
        # On B300-new prefer regular-speed cores for timed evaluations. This
        # ordering only affects the evaluator. Models can use every core.
        groups = sorted(groups, key=lambda group: group[0] % 16 < 2)
    # Only --share-cores splits an SMT pair into two worker slots.
    cores_needed = args.workers // 2 if args.share_cores else args.workers
    model_cpus, eval_cpus = suite.allocate_cpus(
        groups, list(specs), model_cores, cores_needed,
        whole_cores=args.share_cores or worker_cpus == 2, worker_cpus=worker_cpus)
    if available_ram_gib is None:
        from runtime.host_memory import host_memory_info
        info = host_memory_info()
        if info is None:
            raise RuntimeError("Cannot determine available host RAM")
        available_ram_gib = info["available"] / suite.GIB
    host = args.host
    suite_id = f"{host}-suite-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    suite_dir = Path(args.suite_dir).expanduser().resolve() if args.suite_dir else ROOT / "runs" / suite_id
    if suite_dir.exists():
        raise ValueError(f"Suite directory already exists: {suite_dir}")
    fast_default = (Path(f"/dev/shm/ttt-{host}-suites") if os.access("/dev/shm", os.W_OK)
                    else ROOT / ".runtime" / f"{host}-fast")
    runtime_root = Path(args.runtime_root).expanduser().resolve() if args.runtime_root else fast_default
    socket_path = Path("/tmp") / f"ttt-{host}-{hashlib.sha256(str(suite_dir).encode()).hexdigest()[:20]}.sock"

    jobs = {}
    for name, spec in specs.items():
        path, config, mode, seed = spec.path, spec.config, spec.mode, spec.seed
        model_name = args.coder_model_name or (
            config["coder_model_name"] if host == "b200" else "/home/mhm/models/gpt-oss-120b")
        command = [sys.executable, str(ROOT / "runtime" / "run_supervisor.py"), "--",
                   sys.executable, str(ROOT / "orchestrator.py"), "--config", str(path),
                   "--fused-long-attention", "--coder-model-name", model_name,
                   "--hardware-profile", f"{host.upper()}_full_ram",
                   "--evaluation-backend", "shared", "--shared-eval-socket", str(socket_path),
                   "--eval-cpus", str(config["eval_cpus"]),
                   "--advantage-mode", mode, "--seed", str(seed)]
        if args.sandbox_timeout_s is not None:
            command.extend(["--sandbox-timeout-s", str(args.sandbox_timeout_s)])
        cpus = None if args.standalone_models else model_cpus[name]
        jobs[name] = {"config": str(path), "config_sha256": spec.digest, "problem": config["problem"],
                      "advantage_mode": mode, "seed": seed,
                      "sandbox_timeout_s": config["sandbox_timeout_s"], "budget_s": config.get("budget_s"),
                      "gpu_ids": spec.gpu_ids, "cpu_ids": cpus, "command": command,
                      "coder_model_name": model_name, "evaluation_backend": "shared",
                      "evaluation_cpu_ids": eval_cpus, "evaluation_workers": args.workers,
                      "log": str(suite_dir / f"{name}.log"), "status": "planned"}
    for name, directory in args.resume_job:
        _resume_job(name, directory, jobs)
    memory = suite.suite_memory_plan(args, available_ram_gib, jobs, args.workers)
    if args.standalone_models and args.offload_budget_gib is None:
        # Keep the aggregate RAM fit check without imposing a per-trainer cap.
        memory["estimated_offload_headroom_per_run_gib"] = memory["activation_offload_per_run_gib"]
        memory["activation_offload_per_run_gib"] = None
    for name, job in jobs.items():
        settings = suite._runtime_environment(name, job["gpu_ids"], job["cpu_ids"], suite_id,
                                              runtime_root, suite_dir, memory, host=host)
        settings.update(TTT_LAUNCH_ADVANTAGE_DEFAULT=job["advantage_mode"], TRIOUT=str(job["seed"]))
        if not args.standalone_models:
            settings["TTT_SUPERVISOR_STALL_S"] = str(STALL_S)
        job["environment"] = settings
    if args.resume_suite:
        if any(spec.config["problem"] != "ac2" for spec in specs.values()):
            raise ValueError("--resume-suite requires AC2")
        _resume_ac2_jobs(args.resume_suite, jobs)
    service_command = [sys.executable, "-m", "evaluation.shared_service", "--socket", str(socket_path),
                       "--state-dir", str(suite_dir / "evaluation"),
                       "--cpu-ids", ",".join(map(str, eval_cpus)), "--workers", str(args.workers),
                       "--worker-cpus", str(worker_cpus)]
    if args.ac1_memory_guard:
        service_command.append("--ac1-memory-guard")
    if ac1_workers:
        service_command.extend(["--ac1-workers", str(ac1_workers)])
    return {"version": 1, "suite_id": suite_id, "directory": str(suite_dir),
            "service_restarts": args.service_restarts, "memory": memory, "gpu_inventory": inventory,
            "jobs": jobs, "total_evaluation_workers": args.workers,
            "evaluator": {"socket": str(socket_path), "workers": args.workers, "cpu_ids": eval_cpus,
                          **({"ac1_worker_target": ac1_workers} if ac1_workers else {}),
                          "service_cpu_ids": [], "mode": "pairs", "task_configs": {},
                          "candidate_cpus": next(iter(candidate_cpus)) if len(candidate_cpus) == 1 else None,
                          "worker_cpus": worker_cpus,
                          "state_dir": str(suite_dir / "evaluation"),
                          "log": str(suite_dir / "evaluation.log"), "command": service_command}}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        print(json.dumps(plan, indent=2), flush=True)
        if args.dry_run:
            return 0
        for job in plan["jobs"].values():
            model_path = Path(job["coder_model_name"])
            if model_path.is_absolute() and not model_path.is_dir():
                raise ValueError(f"Checkpoint not found: {model_path}")
        return suite.run_plan(plan, args.startup_timeout_s)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[suite] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
