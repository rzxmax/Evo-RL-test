#!/usr/bin/env bash
set -euo pipefail
repo="${EVO_REPO:-/mnt/cunchu/rzx/Evo-RL-test}"
python="${EVO_PYTHON:-/mnt/cunchu/yc/conda_envs/evo-rl/bin/python}"
commit=661955ee8b0a18d3d76f97fb52f03b1bb9765627
assets="${EVO_BASELINE_ROOT:-/mnt/cunchu/rzx/evo_pi05_baseline_661955e}"
source_root="${CR1_SOURCE_ROOT:-/mnt/cunchu/zjk/data/lerobot/fold_cloth}"
base="${PI05_BASE:-$repo/checkpoints/base/pi05_base}"
tokenizer="${PI05_TOKENIZER:-$repo/checkpoints/base/hf_cache/models--google--paligemma-3b-pt-224/snapshots/8a8f89645574ccc2bb49b7c553c95e61006f5a5b}"
mode="${1:---train}"
case "$mode" in
  --prepare-only|--train) ;;
  *) echo "Usage: $0 [--prepare-only|--train]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
mkdir -p "$assets"
checkout="$assets/source"
if [[ ! -d "$checkout" ]]; then
  git -C "$repo" worktree add --detach "$checkout" "$commit"
fi
[[ "$(git -C "$checkout" rev-parse HEAD)" == "$commit" ]]
[[ -z "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]]
export PYTHONPATH="$checkout/src"
export HF_HUB_OFFLINE=1
cd "$checkout"

"$python" - "$assets" "$source_root" "$base" "$tokenizer" <<'PY'
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
from torch.utils.data import default_collate

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.pi05 import processor_pi05
from lerobot.policies.factory import make_pre_post_processors

root, source, base, tokenizer = (Path(q).resolve() for q in sys.argv[1:])
roots = [source / name for name in ("1109", "1110")]
ids = ["local/cr1-1109", "local/cr1-1110"]
merged_id = "local/cr1-1109-1110-baseline"
merged = root / "dataset"
staged = root / "base"
assert (base / "model.safetensors").is_file()
assert (tokenizer / "tokenizer.json").is_file()
expected = [LeRobotDatasetMetadata(name, root=path) for name, path in zip(ids, roots, strict=True)]
if not merged.exists():
    with tempfile.TemporaryDirectory(prefix="merge-", dir=root) as staging:
        pending = Path(staging) / "dataset"
        # Keep each source video intact and let the native merger update metadata.
        aggregate_datasets(ids, merged_id, roots=roots, aggr_root=pending, video_files_size_in_mb=0.001)
        pending.rename(merged)
# The old merger drops the task text from these source parquet schemas.
# Both sources use one task at index zero. Restore that task in the old loader's index format.
source_tasks = [pd.read_parquet(path / "meta/tasks.parquet") for path in roots]
tasks = [table["task"].tolist() for table in source_tasks]
if len(tasks[0]) != 1 or any(task != tasks[0] for task in tasks):
    raise RuntimeError(f"Expected the same single task in both inputs: {tasks}")
task_file = merged / "meta/tasks.parquet"
if pd.read_parquet(task_file).index.tolist() != tasks[0]:
    tmp_tasks = task_file.with_suffix(".pending")
    pd.DataFrame({"task_index": [0]}, index=tasks[0]).to_parquet(tmp_tasks)
    tmp_tasks.replace(task_file)
meta = LeRobotDatasetMetadata(merged_id, root=merged)
frames = sum(m.total_frames for m in expected)
episodes = sum(m.total_episodes for m in expected)
if (meta.total_frames, meta.total_episodes, meta.fps) != (frames, episodes, 30):
    raise RuntimeError(f"Unexpected merged dataset at {merged}. Inspect or choose a fresh EVO_BASELINE_ROOT.")
for key in ("observation.state", "action"):
    if not {"q01", "q99"} <= meta.stats[key].keys():
        raise RuntimeError(f"Missing quantile statistics for {key} in {merged}")

staged.mkdir(exist_ok=True)
weights = staged / "model.safetensors"
if not weights.is_symlink():
    weights.symlink_to(base / weights.name)
elif weights.resolve() != (base / weights.name).resolve():
    raise RuntimeError(f"Staged weight link points to a different Base: {weights}")
cfg_file = json.loads((base / "config.json").read_text())
cfg_file.update(device="cpu", dtype="bfloat16", gradient_checkpointing=True, push_to_hub=False)
(staged / "config.json").write_text(json.dumps(cfg_file, indent=2))
for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
    blob = json.loads((base / filename).read_text())
    steps = []
    for step in blob["steps"]:
        name = step["registry_name"]
        if name in ("relative_actions_processor", "absolute_actions_processor"):
            if step["config"].get("enabled") is not False:
                raise RuntimeError(f"Unexpected enabled action transform: {name}")
            continue
        if name == "tokenizer_processor":
            step["config"]["tokenizer_name"] = str(tokenizer)
        steps.append(step)
    blob["steps"] = steps
    (staged / filename).write_text(json.dumps(blob, indent=2))

policy_cfg = PreTrainedConfig.from_pretrained(staged)
dataset = LeRobotDataset(merged_id, root=merged,
                         delta_timestamps=resolve_delta_timestamps(policy_cfg, meta),
                         video_backend="torchcodec")
features = {**policy_cfg.input_features, **policy_cfg.output_features}
pre, _ = make_pre_post_processors(
    policy_cfg, pretrained_path=str(staged),
    preprocessor_overrides={
        "device_processor": {"device": "cpu"},
        "normalizer_processor": {"stats": meta.stats, "features": features,
                                 "norm_map": policy_cfg.normalization_mapping},
    },
)
for i in (0, expected[0].total_frames - 1, expected[0].total_frames, frames - 1):
    sample = dataset[i]
    assert sample["task"] == tasks[0][0]
    assert tuple(sample["action"].shape) == (50, 16)
    assert bool(sample["action_is_pad"][-1]) == (i in (expected[0].total_frames - 1, frames - 1))
    assert tuple(pre(default_collate([sample]))["action"].shape) == (1, 50, 16)
print(f"Prepared {frames} frames, {episodes} episodes at {merged}", flush=True)

job = {
    "dataset": {"repo_id": merged_id, "root": str(merged), "video_backend": "torchcodec"},
    "output_dir": str(root / "run1_4gpu"), "job_name": "pi05_cr1_snapshot_661955e_4gpu",
    "batch_size": 16, "num_workers": 4, "steps": 32613, "seed": 1000,
    "save_checkpoint": True, "save_freq": 8000, "log_freq": 200,
    "wandb": {"enable": False},
}
(root / "train_config_4gpu.json").write_text(json.dumps(job, indent=2))
PY

if [[ "$mode" == --prepare-only ]]; then
  exit 0
fi
"$python" -c 'import torch; n=torch.cuda.device_count(); assert n == 4, f"Expected 4 visible GPUs, found {n}"'
exec "$python" -m accelerate.commands.launch --multi_gpu --num_processes 4 --num_machines 1 \
  --mixed_precision no --module lerobot.scripts.lerobot_train \
  --config_path="$assets/train_config_4gpu.json" --policy.path="$assets/base" --policy.device=cuda
