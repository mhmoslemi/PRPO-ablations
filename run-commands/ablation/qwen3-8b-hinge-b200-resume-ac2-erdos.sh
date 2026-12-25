#!/bin/sh
set -eu

# Stop the old suite after both checkpoints are saved. AC1 starts fresh.
# AC2 and Erdős resume from their latest checkpoints using their own YAMLs.
exec sh "$(dirname -- "$0")/qwen3-8b-hinge-b200.sh" \
    --resume-job ac2-hinge-s42 runs/ac2-hinge-1225-1554-triout42 \
    --resume-job erdos-hinge-s42 runs/erdos-hinge-1225-1003-triout42 "$@"
