"""Manage trainer restarts and run isolated evaluation between trainer processes."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

# The shell launchers also run this module as a script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.console import bind_setting_log, setting_log_only

NEXT_STEP_RESTART = "pending step checkpointed; starting the next step"
# Opt-in: seconds without a new line in the run's temirnal.log before a trainer
# counts as frozen. It is then killed and resumed like any other killed trainer.
STALL_ENV = "TTT_SUPERVISOR_STALL_S"
MAX_STALLS = 3  # in a row at the same checkpoint


def request_restart(reason):
    path = os.environ.get("TTT_SUPERVISOR_RESTART_FILE")
    if path:
        Path(path).write_text(str(reason), encoding="utf-8")


def request_evaluation(batch_path):
    Path(os.environ["TTT_SUPERVISOR_EVAL_FILE"]).write_text(
        str(Path(batch_path).resolve()), encoding="utf-8")


def _resume_command(command, run_dir):
    cleaned = []
    skip = False
    for argument in command:
        if skip:
            skip = False
            continue
        if argument in ("--resume", "--resume-from"):
            skip = True
            continue
        if argument.startswith("--resume=") or argument.startswith("--resume-from="):
            continue
        cleaned.append(argument)
    return [*cleaned, "--resume", str(run_dir)]


def _uses_shared_evaluation(command):
    """Match argparse's last explicit backend without importing the trainer."""
    backend = None
    for index, argument in enumerate(command):
        if argument == "--evaluation-backend" and index + 1 < len(command):
            backend = command[index + 1]
        elif argument.startswith("--evaluation-backend="):
            backend = argument.split("=", 1)[1]
    return backend == "shared"


def restart_training(run_dir, *, continue_step=True):
    """Replace a stopped trainer while retaining its unfinished rollout batch."""
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "orchestrator.py"),
               *sys.argv[1:]]
    argv = _resume_command(command, Path(run_dir).resolve())
    if not continue_step:
        argv = [argument for argument in argv if argument not in ("--finish-pending-step", "--resume-pending-evaluations")]
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe(sys.executable, argv, dict(os.environ, TTT_SUPERVISOR_CONTINUE_STEP="1" if continue_step else "0"))


def _mtime(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def _run_directory(run_file):
    try:
        return Path(run_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None  # the trainer has not made its run directory durable yet


def supervise(command, *, initial_delay=2.0, maximum_delay=60.0):
    if not command:
        raise ValueError("missing trainer command")
    resume_ac2 = os.environ.get("TTT_SUPERVISOR_RESUME_AC2") == "1"
    if resume_ac2 and ("--resume" not in command or not _uses_shared_evaluation(command)):
        raise ValueError("AC2 suite recovery requires a shared evaluation resume")
    stall_s = float(os.environ.get(STALL_ENV) or 0)
    stalls, stalled_checkpoint = 0, None

    with tempfile.TemporaryDirectory(prefix="ttt-supervisor-") as temporary:
        run_file = Path(temporary) / "run_dir"
        restart_file = Path(temporary) / "restart"
        eval_file = Path(temporary) / "evaluation"
        environment = dict(
            os.environ,
            TTT_SUPERVISOR_RUN_FILE=str(run_file),
            TTT_SUPERVISOR_RESTART_FILE=str(restart_file),
            TTT_SUPERVISOR_EVAL_FILE=str(eval_file),
            TTT_SUPERVISOR_CONFIG_SNAPSHOT=str(Path(temporary) / "launch.yaml"),
            TTT_SUPERVISOR_CONTINUE_STEP="1" if resume_ac2 else "0",
        )
        if hasattr(os, "sched_getaffinity"):
            # Preserve launch permissions before a library narrows the trainer's mask.
            environment["TTT_LOCAL_EVAL_CPU_IDS"] = ",".join(map(str, sorted(os.sched_getaffinity(0))))
        child = None
        stopping = False

        def stop(signum, _frame):
            nonlocal stopping
            stopping = True
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    pass

        previous = {
            signum: signal.signal(signum, stop)
            for signum in (signal.SIGINT, signal.SIGTERM)
        }
        delay = float(initial_delay)
        try:
            active_command = list(command)
            while True:
                restart_file.unlink(missing_ok=True)
                eval_file.unlink(missing_ok=True)
                child = subprocess.Popen(
                    active_command,
                    env=environment,
                    start_new_session=True,
                )
                started, stalled = time.time(), False
                while True:
                    try:
                        returncode = child.wait(timeout=min(30.0, stall_s) if stall_s > 0 else None)
                        break
                    except subprocess.TimeoutExpired:
                        watched = _run_directory(run_file)
                        if stopping or stalled or watched is None:
                            continue
                        # A resumed trainer starts with the frozen one's old log.
                        quiet = time.time() - max(started, _mtime(watched / "temirnal.log") or started)
                        if quiet <= stall_s:
                            continue
                        checkpoint = _mtime(watched / "training_state.pt")
                        stalls = stalls + 1 if checkpoint == stalled_checkpoint else 1
                        stalled, stalled_checkpoint = True, checkpoint
                        print(f"[supervisor] trainer wrote nothing for {quiet:.0f}s; killing it as frozen "
                              f"({stalls}/{MAX_STALLS} at this checkpoint)", flush=True)
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                if stalled and stalls >= MAX_STALLS:
                    print(f"[supervisor] trainer froze {MAX_STALLS} times at the same checkpoint; giving up",
                          file=sys.stderr, flush=True)
                    return 1
                restart_requested = restart_file.is_file()
                evaluation_requested = returncode == 0 and eval_file.is_file()
                killed = returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)
                # Shared evaluations and their committed rollout inputs are
                # durable. Reconnect after a killed trainer rather than moving
                # its pending step aside and evaluating new stochastic code.
                continue_shared = killed and _uses_shared_evaluation(active_command)
                environment["TTT_SUPERVISOR_CONTINUE_STEP"] = (
                    "1" if evaluation_requested or restart_requested or continue_shared else "0")
                if restart_requested and restart_file.read_text(encoding="utf-8").strip() == NEXT_STEP_RESTART:
                    command = [argument for argument in command if argument not in ("--finish-pending-step", "--resume-pending-evaluations")]
                    environment["TTT_SUPERVISOR_CONTINUE_STEP"] = "0"
                if stopping or not (killed or restart_requested or evaluation_requested):
                    return returncode
                try:
                    run_dir = Path(run_file.read_text(encoding="utf-8").strip()).resolve()
                except (OSError, ValueError):
                    print(
                        "[supervisor] trainer exited before its run directory became durable",
                        file=sys.stderr,
                        flush=True,
                    )
                    return returncode or 1
                if not (run_dir / "config.json").is_file():
                    print(
                        f"[supervisor] cannot resume {run_dir}: config.json is missing",
                        file=sys.stderr,
                        flush=True,
                    )
                    return returncode or 1
                if evaluation_requested:
                    batch_path = Path(eval_file.read_text(encoding="utf-8").strip()).resolve()
                    if not batch_path.is_relative_to(run_dir):
                        raise RuntimeError("requested evaluation is outside the current run")
                    evaluation_environment = dict(environment, CUDA_VISIBLE_DEVICES="")
                    evaluation_environment.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                    bind_setting_log(run_dir / "setting.log")
                    setting_log_only("[supervisor] trainer exited; starting isolated TriMul evaluation", flush=True)
                    child = subprocess.Popen(
                        [command[0], "-m", "runtime.trimul_evaluation", str(batch_path)],
                        env=evaluation_environment,
                        start_new_session=True,
                    )
                    returncode = child.wait()
                    if stopping or returncode:
                        return returncode or 128 + signal.SIGINT
                    setting_log_only("[supervisor] evaluation finished; restoring the trainer", flush=True)
                    active_command = _resume_command(command, run_dir)
                    delay = float(initial_delay)
                    continue
                reason = (
                    restart_file.read_text(encoding="utf-8").strip()
                    if restart_requested else
                    "trainer was SIGKILLed; vLLM workers are being reaped"
                )
                print(f"[supervisor] {reason}. Resuming {run_dir} in "
                      f"{delay:g}s ...", flush=True)
                time.sleep(delay)
                if stopping:
                    return 128 + signal.SIGINT
                active_command = _resume_command(command, run_dir)
                delay = min(float(maximum_delay), max(delay, 1.0) * 2.0)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def main():
    arguments = sys.argv[1:]
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    raise SystemExit(supervise(arguments))


if __name__ == "__main__":
    main()
