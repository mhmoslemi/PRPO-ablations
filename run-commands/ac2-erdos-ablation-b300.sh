#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/.."

# Each model uses its YAML seed and both assigned GPUs. The evaluator pins
# one candidate to each SMT thread on 84 physical cores. RAM is preflight only.
set -- -m runtime.run_seed_suite \
    --job configs/ac2.yaml hinge "${AC2_HINGE_GPUS:-0,1}" \
    --job configs/ac2.yaml entropic "${AC2_ENTROPIC_GPUS:-2,4}" \
    --job configs/erdos.yaml hinge "${ERDOS_HINGE_GPUS:-6,7}" \
    --standalone-models --share-cores --workers "${WORKERS:-168}" \
    --model-ram-reserve-gib 400 --eval-ram-per-worker-gib 0.5 "$@"

# B300-new has the Python development headers in the user's home directory.
if [ -x "$HOME/.local/bin/with-py312-headers" ]; then
    exec "$HOME/.local/bin/with-py312-headers" python3 "$@"
fi
exec "${PYTHON:-python3}" "$@"
