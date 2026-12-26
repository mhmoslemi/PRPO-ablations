#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

if [ -z "${PYTHON:-}" ] && [ -x /root/nas/Mohammad/unsloth_env/bin/python3 ]; then
    export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

# Run after the old suite stops. Each task resumes from its latest checkpoint.
# AC1 targets 53 workers. Either task can use all 80 when the other is idle.
exec "${PYTHON:-python3}" -B -m runtime.run_seed_suite \
    --host b200 --coder-model-name Qwen/Qwen3-8B \
    --job configs/ac1.yaml hinge 0,1 \
    --job configs/ac2.yaml hinge 6,7 \
    --resume-job ac1-hinge-s42 runs/ac1-hinge-1226-0309-triout42 \
    --resume-job ac2-hinge-s42 runs/ac2-hinge-1225-1554-triout42 \
    --standalone-models --workers 80 --worker-cpus 1 --ac1-worker-share 2/3 \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
