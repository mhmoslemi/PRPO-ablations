#!/bin/sh
set -eu

# Reuse the six AC2 run directories, with fresh logs and a new shared queue.
CDPATH= cd -- "$(dirname -- "$0")/../.."
exec sh run-commands/ac2/ablation-b300.sh \
    --sandbox-timeout-s 1200 \
    --resume-suite runs/b300-suite-20261219-213849-8d18198a "$@"
