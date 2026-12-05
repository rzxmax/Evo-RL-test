"""Evaluate a LeRobot PI0.5 checkpoint on recorded trajectories without a robot."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_model

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import processor_pi05  # noqa: F401 - registers PI0.5 processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_STATE

ARM_INDICES = [*range(7), *range(8, 15)]
GRIPPER_INDICES = [7, 15]


def summarize(rows):
    values = torch.cat(rows).float()
    return {
        "mean": round(values.mean().item(), 5),
        "p95": round(torch.quantile(values, 0.95).item(), 5),
        "max": round(values.max().item(), 5),
    }


@torch.inference_mode()
def evaluate(root, policy, preprocess, postprocess, samples):
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    dataset = LeRobotDataset(
        repo_id=f"local/{root.name}",
        root=root,
        delta_timestamps={ACTION: [step / fps for step in range(policy.config.chunk_size)]},
        video_backend="torchcodec",
    )
    indices = torch.linspace(0, len(dataset) - 1, min(samples, len(dataset))).round().long().tolist()
    metrics = {}
    episodes = set()
    valid_steps = 0
    for index in indices:
        sample = dataset[index]
        observed = {key: sample[key] for key in policy.config.input_features}
        observed["task"] = sample["task"]
        prediction = postprocess(policy.predict_action_chunk(preprocess(observed)))[0].float().cpu()
        recorded = sample[ACTION].float()
        state = sample[OBS_STATE].float()
        if prediction.shape != recorded.shape or not torch.isfinite(prediction).all():
            raise ValueError(f"{root}, frame {index}: invalid action block {prediction.shape}")

        valid = ~sample[f"{ACTION}_is_pad"].bool()
        arm_prediction = prediction[:, ARM_INDICES]
        arm_recorded = recorded[:, ARM_INDICES]
        arm_state = state[ARM_INDICES]
        gripper_prediction = prediction[:, GRIPPER_INDICES]
        gripper_recorded = recorded[:, GRIPPER_INDICES]
        row = {
            "first_arm_prediction_vs_state_max_rad": (arm_prediction[0] - arm_state).abs().max(),
            "first_arm_recorded_vs_state_max_rad": (arm_recorded[0] - arm_state).abs().max(),
            "first_arm_prediction_vs_recorded_max_rad": (arm_prediction[0] - arm_recorded[0]).abs().max(),
            "arm_chunk_absolute_error_rad": (arm_prediction[valid] - arm_recorded[valid]).abs(),
            "arm_hold_baseline_absolute_error_rad": (arm_recorded[valid] - arm_state).abs(),
            "gripper_chunk_absolute_error": (gripper_prediction[valid] - gripper_recorded[valid]).abs(),
            "gripper_outside_unit_interval_fraction": (
                (gripper_prediction[valid] < 0) | (gripper_prediction[valid] > 1)
            ).float(),
        }
        for name, values in row.items():
            metrics.setdefault(name, []).append(values.reshape(-1))
        valid_steps += valid.sum().item()
        episodes.add(sample["episode_index"].item())
    return {
        "dataset": str(root),
        "samples": len(indices),
        "episodes": len(episodes),
        "valid_action_steps": valid_steps,
        "metrics": {name: summarize(rows) for name, rows in metrics.items()},
    }



@torch.inference_mode()
def evaluate_trajectories(root, policy, preprocess, postprocess, episode_count, execution_steps):
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    dataset = LeRobotDataset(
        repo_id=f"local/{root.name}",
        root=root,
        delta_timestamps={ACTION: [step / fps for step in range(execution_steps)]},
        video_backend="torchcodec",
    )
    if episode_count > dataset.num_episodes:
        raise ValueError(f"{root} only has {dataset.num_episodes} episodes")
    selected = torch.linspace(0, dataset.num_episodes - 1, episode_count).round().long().tolist()
    trajectory_results = []
    all_errors = {name: [] for name in ("arm", "hold", "gripper", "gripper_clipped", "gripper_opposite")}
    for episode_index in selected:
        episode = dataset.meta.episodes[episode_index]
        start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
        chunks = {name: [] for name in all_errors}
        first_arm_jumps = []
        for index in range(start, stop, execution_steps):
            sample = dataset[index]
            observed = {key: sample[key] for key in policy.config.input_features}
            observed["task"] = sample["task"]
            valid_steps = min(execution_steps, stop - index)
            predicted = postprocess(policy.predict_action_chunk(preprocess(observed)))[0, :valid_steps]
            predicted = predicted.float().cpu()
            recorded = sample[ACTION][:valid_steps].float()
            if predicted.shape != recorded.shape or not torch.isfinite(predicted).all():
                raise ValueError(f"{root}, episode {episode_index}, frame {index}: invalid prediction")
            state = sample[OBS_STATE].float()
            predicted_arm, recorded_arm = predicted[:, ARM_INDICES], recorded[:, ARM_INDICES]
            predicted_gripper = predicted[:, GRIPPER_INDICES]
            recorded_gripper = recorded[:, GRIPPER_INDICES]
            first_arm_jumps.append((predicted_arm[0] - state[ARM_INDICES]).abs().max().reshape(1))
            chunks["arm"].append((predicted_arm - recorded_arm).abs().flatten())
            chunks["hold"].append((state[ARM_INDICES] - recorded_arm).abs().flatten())
            chunks["gripper"].append((predicted_gripper - recorded_gripper).abs().flatten())
            chunks["gripper_clipped"].append((predicted_gripper.clamp(0, 1) - recorded_gripper).abs().flatten())
            opposite = ((recorded_gripper <= 0.1) & (predicted_gripper >= 0.9)) | (
                (recorded_gripper >= 0.9) & (predicted_gripper <= 0.1)
            )
            chunks["gripper_opposite"].append(opposite.float().flatten())
        assert sum(values.numel() for values in chunks["arm"]) == (stop - start) * len(ARM_INDICES)
        result = {
            "episode": episode_index,
            "frames": stop - start,
            **{name: summarize(values)["mean"] for name, values in chunks.items()},
            "max_first_arm_jump_rad": summarize(first_arm_jumps)["max"],
        }
        print(json.dumps({"dataset": root.name, **result}), flush=True)
        trajectory_results.append(result)
        for name, values in chunks.items():
            all_errors[name].extend(values)
    metrics = {name: summarize(values) for name, values in all_errors.items()}
    metrics["gripper_opposite"] = {"fraction": metrics["gripper_opposite"]["mean"]}
    print(json.dumps({
        "dataset": root.name,
        "episodes": len(trajectory_results),
        "frames": sum(result["frames"] for result in trajectory_results),
        "metrics": metrics,
        "episode_mae": {
            name: summarize([torch.tensor([result[name] for result in trajectory_results])])
            for name in ("arm", "gripper")
        },
    }, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--processor-checkpoint", type=Path, help="Use the CR1 normalization and action layout from this checkpoint"
    )
    parser.add_argument("--dataset", required=True, type=Path, nargs="+")
    parser.add_argument("--samples-per-dataset", type=int, default=24)
    parser.add_argument("--episodes-per-dataset", type=int, default=0, help="Replay complete episodes")
    parser.add_argument("--execution-steps", type=int, default=35)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples_per_dataset < 1:
        parser.error("--samples-per-dataset must be positive")

    checkpoint = args.checkpoint
    if (checkpoint / "pretrained_model").is_dir():
        checkpoint = checkpoint / "pretrained_model"
    processor_checkpoint = args.processor_checkpoint or checkpoint
    if (processor_checkpoint / "pretrained_model").is_dir():
        processor_checkpoint = processor_checkpoint / "pretrained_model"
    torch.manual_seed(args.seed)
    config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(config, PI05Config):
        parser.error("Expected a PI0.5 checkpoint")
    if args.processor_checkpoint:
        processor_config = PreTrainedConfig.from_pretrained(processor_checkpoint)
        if not isinstance(processor_config, PI05Config):
            parser.error("Expected a PI0.5 processor checkpoint")
        config.output_features[ACTION] = processor_config.output_features[ACTION]
    if config.output_features[ACTION].shape != (16,):
        parser.error("Expected the 16-dimensional CR1 action format; specify --processor-checkpoint for base")
    config.device = args.device
    config.gradient_checkpointing = False
    if args.episodes_per_dataset < 0:
        parser.error("--episodes-per-dataset cannot be negative")
    if not 1 <= args.execution_steps <= config.chunk_size:
        parser.error(f"--execution-steps must be between 1 and {config.chunk_size}")
    policy = PI05Policy(config)
    weights = str(checkpoint / "model.safetensors")
    with safe_open(weights, framework="pt") as tensors:
        bare_model_keys = all(not key.startswith("model.") for key in tensors.keys())
    load_model(policy.model if bare_model_keys else policy, weights, strict=True)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(
        config,
        pretrained_path=str(processor_checkpoint),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    for root in args.dataset:
        if args.episodes_per_dataset:
            evaluate_trajectories(
                root, policy, preprocess, postprocess, args.episodes_per_dataset, args.execution_steps
            )
            continue
        result = evaluate(root, policy, preprocess, postprocess, args.samples_per_dataset)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
