#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
evo_bin=/mnt/cunchu/yc/conda_envs/evo-rl/bin

export CUDA_VISIBLE_DEVICES=1,2,3
export HF_HUB_CACHE="$PWD/checkpoints/base/hf_cache"
export HF_HUB_OFFLINE=1

exec "$evo_bin/accelerate" launch \
  --multi_gpu --num_machines=1 --num_processes=3 \
  "$evo_bin/lerobot-train" \
  --config_path=configs/pi05_fold_maojin_1205_3gpu.json \
  --policy.path=checkpoints/base/pi05_base \
  --policy.max_state_dim=16 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false
