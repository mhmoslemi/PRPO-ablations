"""Native AHC judging for the B300-MhM paper comparisons, one candidate per core."""

import argparse
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time

from evaluation.ahc_assets import cache_directory, sha256, verify_cache, verify_sources

PROTOCOL = "paper-gcc15-cpp23-strict2-v1"
GCC = Path.home() / "ahc-paper-tools" / "gcc"
COMPILER = GCC / "bin/x86_64-conda-linux-gnu-g++"
VERSION = "x86_64-conda-linux-gnu-g++ (conda-forge gcc 15.2.0-20) 15.2.0"
FLAGS = (
    "-DATCODER -DNOMINMAX -DONLINE_JUDGE -DOR_PROTO_DLL= -DPROTOBUF_USE_DLLS "
    "-DUSE_BOP -DUSE_CBC -DUSE_CLP -DUSE_GLOP -DUSE_LP_PARSER -DUSE_MATH_OPT "
    "-DUSE_PDLP -DUSE_SCIP -O2 -Wall -Wextra -fconstexpr-depth=1024 "
    "-fconstexpr-loop-limit=524288 -fconstexpr-ops-limit=2097152 -fmodules "
    "-ftrivial-auto-var-init=zero -march=native -pthread -std=gnu++23 "
    "-Wl,--as-needed -fopenmp -lstdc++exp"
).split()
CASES = 150
SECONDS = 2
RSS_KIB = 1024 * 1024


def worker_environment():
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("Cannot isolate an AHC worker on one logical CPU")
    env = dict(os.environ, LD_LIBRARY_PATH=str(GCC / "lib"))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    return cpu, env


def compile_program(code, work, env):
    source = work / "Main.cpp"
    source.write_text(code)
    log = work / "build.log"
    command = [str(COMPILER), str(source), "-o", str(work / "a.out"), *FLAGS]
    with log.open("wb") as output:
        try:
            result = subprocess.run(command, cwd=work, env=env, stdout=output,
                                    stderr=subprocess.STDOUT, timeout=90)
        except subprocess.TimeoutExpired:
            return "Compilation exceeded 90 seconds"
    if result.returncode:
        with log.open("rb") as stream:
            return stream.read(1000).decode(errors="replace") or "Compilation failed"
    return None


def verdict(cpu, wall, rss, status, valid):
    if max(cpu, wall) > SECONDS:
        return "TIME_LIMIT_EXCEEDED"
    if rss > RSS_KIB:
        return "MEMORY_LIMIT_EXCEEDED"
    if status:
        return "RUNTIME_ERROR"
    return "ACCEPTED" if valid else "WRONG_ANSWER"


def run_case(problem, seed, work, cache, env):
    inp = cache / "public_inputs_150" / f"{problem}_inputs" / f"{problem}_{seed:06d}_input.txt"
    output = work / f"{seed:03d}.out"
    binary = str(work / "a.out")
    # Match the saved comparison: start immediately before fork, end after wait4.
    with inp.open("rb") as fi, output.open("wb") as fo, (work / f"{seed:03d}.err").open("wb") as fe:
        start = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            try:
                os.setsid()
                os.dup2(fi.fileno(), 0)
                os.dup2(fo.fileno(), 1)
                os.dup2(fe.fileno(), 2)
                resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
                resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.alarm(4)
                os.execve(binary, [binary], env)
            except BaseException:
                os._exit(127)
        _, status, usage = os.wait4(pid, 0)
        wall = time.perf_counter() - start
    cpu = usage.ru_utime + usage.ru_stime
    tester = cache / "tester_binaries" / f"{problem}_tester"
    judged = subprocess.run([str(tester), str(inp), str(output)], capture_output=True,
                            text=True, timeout=15, errors="replace")
    match = re.search(r"Score = (\d+)\s*$", judged.stderr)
    good = judged.returncode == 0 and match is not None
    decision = verdict(cpu, wall, usage.ru_maxrss, status, good)
    return dict(seed=seed, judge_result=decision, absolute_score=int(match[1]) if good else 0,
                cpu_seconds=cpu, wall_seconds=wall, execution_time=max(cpu, wall),
                memory_usage=usage.ru_maxrss * 1024, peak_kib=usage.ru_maxrss,
                exitcode=status, message=judged.stderr[-1000:])


def evaluate(request):
    problem = request["problem"]
    if problem not in ("ahc039", "ahc058") or request["budget_s"] != SECONDS:
        raise ValueError("Paper evaluation requires AHC039 or AHC058 with budget_s=2")
    cpu, env = worker_environment()
    cache = Path(request["cache"])
    work = Path(request["scratch"])
    work.mkdir(parents=True, exist_ok=False)
    env["TMPDIR"] = str(work)
    error = compile_program(request["code"], work, env)
    cases = []
    if error:
        cases.append(dict(seed=0, judge_result="COMPILATION_ERROR", absolute_score=0, message=error))
    else:
        for seed in range(CASES):
            cases.append(run_case(problem, seed, work, cache, env))
            if cases[-1]["judge_result"] != "ACCEPTED":
                break
    cases.extend(dict(seed=i, judge_result="SKIPPED", absolute_score=0)
                 for i in range(len(cases), CASES))
    return dict(problem_id=problem, num_public_cases=CASES, case_results=cases,
                identity=dict(protocol=PROTOCOL, cpu=cpu, threads=1, compiler=VERSION))


def check(problem):
    sources_hash = verify_sources()
    cache = verify_cache(problem)
    _, env = worker_environment()
    version = subprocess.check_output([str(COMPILER), "--version"], text=True, env=env).splitlines()[0]
    if version != VERSION:
        raise RuntimeError(f"Expected {VERSION}, got {version}")
    answer = "4\n0 0\n100000 0\n100000 100000\n0 100000\n" if problem == "ahc039" else "-1\n" * 500
    code = ('#include <bits/stdc++.h>\nstatic_assert(__cplusplus >= 202302L);\n'
            'int main(){std::cout << ' + json.dumps(answer) + ';}\n')
    with tempfile.TemporaryDirectory(prefix="ahc-paper-check-") as tmp:
        work = Path(tmp)
        error = compile_program(code, work, env)
        if error:
            raise RuntimeError(error)
        case = run_case(problem, 0, work, cache_directory(), env)
        if case["judge_result"] != "ACCEPTED":
            raise RuntimeError(f"Paper judge preflight failed: {case}")
    return dict(python=sys.executable, prefix=sys.prefix, tools={"compiler": version},
                dependencies={}, benchmark=dict(problem=problem, protocol=PROTOCOL,
                sources_sha256=sources_hash, cache=cache, runner_sha256=sha256(__file__),
                compiler_sha256=sha256(COMPILER), flags=FLAGS, threads=1,
                max_cpu_seconds=SECONDS, max_wall_seconds=SECONDS, max_rss_kib=RSS_KIB))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", choices=["ahc039", "ahc058"])
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check(args.check)))
    else:
        request_path, result_path = args.paths
        result = evaluate(json.loads(request_path.read_text()))
        result_path.write_text(json.dumps(result, allow_nan=False))
