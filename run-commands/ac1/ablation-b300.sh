#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

# Three Hinge seeds share one FIFO. Each evaluator uses one thread on a
# different physical core. The models inherit normal standalone settings.
# Pass --dry-run to inspect the plan, or --gpus 0,1,2,4,6,7 to change pairs.
set -- -m runtime.run_seed_suite \
    --config configs/ac1.yaml --runs hinge:1,hinge:2,hinge:3 --gpus-per-run 2 \
    --standalone-models --worker-cpus 1 --workers "${WORKERS:-98}" \
    --model-ram-reserve-gib 400 "$@"

if [ -x "$HOME/.local/bin/with-py312-headers" ]; then
    exec "$HOME/.local/bin/with-py312-headers" python3 "$@"
fi
exec "${PYTHON:-python3}" "$@"
