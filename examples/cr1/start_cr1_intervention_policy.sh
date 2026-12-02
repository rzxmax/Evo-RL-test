#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CHECKPOINT="${CR1_CHECKPOINT:-${REPO_ROOT}/checkpoints/pretrain/fold_cloth_7epoch_260ep/pretrained_model}"
exec bash "${SCRIPT_DIR}/start_cr1_lerobot_pi05.sh" \
    --intervention-session --checkpoint "${CHECKPOINT}" "$@"
