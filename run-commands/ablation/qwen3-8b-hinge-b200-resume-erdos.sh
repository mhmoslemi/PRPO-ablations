#!/bin/sh
set -eu

# Run after the current Erdős step is checkpointed and the old suite has stopped.
# AC1 and AC2 start fresh. Each trainer reads its own YAML.
exec sh "$(dirname -- "$0")/qwen3-8b-hinge-b200.sh" \
    --resume-job erdos-hinge-s42 runs/erdos-hinge-1225-1003-triout42 "$@"
