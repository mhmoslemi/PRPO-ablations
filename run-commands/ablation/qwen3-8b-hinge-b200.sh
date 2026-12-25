#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

# Use the same training environment as the B200 AC1 launcher.
if [ -z "${PYTHON:-}" ] && [ -x /root/nas/Mohammad/unsloth_env/bin/python3 ]; then
    export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

# AC1 gets 53 of 80 workers under contention. AC2 and Erdős split the
# remaining workers and can use all 80 while AC1 has no work.
# Pass --dry-run to check placement without starting any jobs.
exec "${PYTHON:-python3}" -B -m runtime.run_seed_suite \
    --host b200 --coder-model-name Qwen/Qwen3-8B \
    --job configs/ac1.yaml hinge 0,1 \
    --job configs/ac2.yaml hinge 6 \
    --job configs/erdos.yaml hinge 7 \
    --standalone-models --workers 80 --worker-cpus 1 --ac1-worker-share 2/3 \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
