#!/bin/sh
# This launcher is only for the interrupted step 10 of this AC1 run.
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
case "$*" in
  --run|--check) ;;
  *) echo "Usage: sh run-commands/ac1/resume-step10-b200.sh --check | --run" >&2; exit 2 ;;
esac
export VIRTUAL_ENV=/root/nas/Mohammad/unsloth_env
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec "$VIRTUAL_ENV/bin/python3" -B -m runtime.resume_ac1_b200 "$1"
