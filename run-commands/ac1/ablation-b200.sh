#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

# Use the B200 training environment even from a fresh SSH shell.
if [ -z "${PYTHON:-}" ] && [ -x /root/nas/Mohammad/unsloth_env/bin/python3 ]; then
    export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

# One GPU per seed. All three share 80 single-CPU workers on distinct cores.
# Keep the existing B200 AC1 evaluator guard and RAM planning allowances.
exec "${PYTHON:-python3}" -B -m runtime.run_seed_suite \
    --host b200 --config configs/ac1.yaml --runs hinge:1,hinge:2,hinge:3 \
    --gpus 5,6,7 --gpus-per-run 1 --standalone-models \
    --workers 80 --worker-cpus 1 --ac1-memory-guard \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
