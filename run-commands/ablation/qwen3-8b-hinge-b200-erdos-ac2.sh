#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

if [ -z "${PYTHON:-}" ] && [ -x /root/nas/Mohammad/unsloth_env/bin/python3 ]; then
    export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

# Start both runs fresh. All 80 workers serve one FIFO queue in submission order.
exec "${PYTHON:-python3}" -B -m runtime.run_seed_suite \
    --host b200 --coder-model-name Qwen/Qwen3-8B \
    --job configs/erdos.yaml hinge 0,1 \
    --job configs/ac2.yaml hinge 6,7 \
    --standalone-models --workers 80 --worker-cpus 1 \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
