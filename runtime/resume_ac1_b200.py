"""Keep the B200 step-10 trainer snapshot and run the checkout's AC1 evaluator."""

from collections import deque
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from runtime import run_b300_suite as suite


def main(argv):
    if argv not in (["--check"], ["--run"]):
        raise SystemExit("Specify --check or --run.")
    snapshot = suite.ROOT / ".runtime/ac1-recover-1220-0419-step10"
    run = suite.ROOT / "runs/ac1-hinge-1220-0419-triout100"
    for path in ("recover.py", "runtime/run_supervisor.py", "orchestrator.py"):
        if not (snapshot / path).is_file():
            raise SystemExit(f"[stop] Missing B200 recovery file {snapshot / path}")

    args = suite.parser().parse_args([
        "--host", "b200", "--tasks", "ac1", "--ac1-gpus", "6,7", "--ac1-resume", str(run),
        "--workers", "80", "--worker-cpus", "1", "--ac1-memory-guard",
        # Same 98 GiB evaluation planning allowance as hinge-b200.sh.
        "--eval-ram-per-worker-gib", "1.225", "--model-cores-per-run", "6", "--host-reserve-gib", "2"])
    plan = suite.build_plan(args, trainer_root=snapshot)
    job = plan["jobs"]["ac1"]
    # Use the original read-only inspector. Its --run entry point would start
    # the old 98-worker evaluator bundled with the trainer.
    keys = ("AVAILABLE_GPUS", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
            "TTT_LAUNCH_ADVANTAGE_DEFAULT", "TRIOUT", "HF_HUB_OFFLINE",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    env = suite._job_environment({key: job["environment"][key] for key in keys})
    with (run / "shared_eval/controller.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Probe Linux's hard limit in a throwaway process, never the trainer.
        if sys.platform.startswith("linux"):
            probe = subprocess.run([
                sys.executable, "-B", "-c",
                "from evaluation.shared_service import AC1MemoryGuard; AC1MemoryGuard.limit_worker()",
            ], env=env)
            if probe.returncode:
                return probe.returncode
        check = subprocess.run([sys.executable, "-B", str(snapshot / "recover.py"), "--inspect"],
                               input=json.dumps(job), text=True, env=env)
        if check.returncode:
            return check.returncode
        print("[check] AC1 evaluation limit 50 GiB per process, pause below 250 GiB, resume above 300 GiB.")
        if argv == ["--check"]:
            print("[check] Ready. No models or evaluators launched.")
            return 0
        backup = run / "_recovery" / plan["suite_id"]
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copytree(run / "step10", backup / "step10")
        shutil.copyfile(run / "shared_eval/identity.json", backup / "identity.json")
        print(f"[resume] Original step-10 backup: {backup}")

    log = Path(job["log"])
    print(f"[resume] Trainer log: {log}")
    rc = suite.run_plan(plan, args.startup_timeout_s)
    if rc and log.is_file():
        with log.open(errors="replace") as handle:
            print("".join(deque(handle, maxlen=24)), file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
