#!/bin/sh
set -eu

# Hinge against entropic on configs/ac2.yaml, seeds 1-3 each: six runs, and
# nothing but the advantage mode and the seed differs between them.
# Launch without taskset. Each model inherits the normal shell CPU and
# thread settings. Only evaluation is pinned, two workers per physical core.
#
#   sh run-commands/ac2/ablation-b300.sh --dry-run     # print the plan, start nothing
#   sh run-commands/ac2/ablation-b300.sh
#   WORKERS=160 sh run-commands/ac2/ablation-b300.sh   # an even number of your own
CDPATH= cd -- "$(dirname -- "$0")/../.."
RUNS="${RUNS:-hinge:1,hinge:2,hinge:3,entropic:1,entropic:2,entropic:3}"
if [ "$(nproc --all)" -eq 256 ]; then
    # B300-new preflight RAM estimate only. Trainers size offload automatically.
    set -- --model-ram-reserve-gib 200 "$@"
fi
exec "${PYTHON:-python3}" -m runtime.run_seed_suite \
    --config configs/ac2.yaml --runs "$RUNS" --standalone-models \
    --workers "${WORKERS:-168}" --share-cores \
    --eval-ram-per-worker-gib 0.5 "$@"
