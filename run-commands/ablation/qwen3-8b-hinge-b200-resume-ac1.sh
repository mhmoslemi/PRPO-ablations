#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

if [ -z "${PYTHON:-}" ] && [ -x /root/nas/Mohammad/unsloth_env/bin/python3 ]; then
    export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

# After the previous suite stops, resume AC1 from its latest completed
# checkpoint. Generation and training use all four GPUs and AC1 has all 80 workers.
exec "${PYTHON:-python3}" -B -m runtime.run_seed_suite \
    --host b200 --coder-model-name Qwen/Qwen3-8B \
    --job configs/ac1.yaml hinge 0,1,6,7 \
    --resume-job ac1-hinge-s42 runs/ac1-hinge-1226-0309-triout42 \
    --standalone-models --workers 80 --worker-cpus 1 \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
