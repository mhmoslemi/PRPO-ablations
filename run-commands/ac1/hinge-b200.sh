#!/bin/sh
set -eu

# One AC1 run on GPUs 6 and 7. The shared FIFO pins up to 80 candidates to
# separate cores, one thread each. Six other cores handle the model and broker.
# 80 x 1.225 GiB keeps the previous 98 GiB planning allowance for evaluation
# so reducing concurrency does not raise the trainer's automatic offload cap.
# Add --dry-run to check placement or --ac1-resume runs/AC1_RUN to resume.
CDPATH= cd -- "$(dirname -- "$0")/../.."
exec "${PYTHON:-python3}" -m runtime.run_b300_suite \
    --host b200 --tasks ac1 --ac1-gpus 6,7 \
    --ac1-config "${TTT_CONFIG:-configs/ac1.yaml}" \
    --workers 80 --worker-cpus 1 --ac1-memory-guard --model-cores-per-run 6 \
    --eval-ram-per-worker-gib 1.225 --host-reserve-gib 2 "$@"
