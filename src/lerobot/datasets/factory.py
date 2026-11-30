#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.aggregate import validate_all_metadata
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
from lerobot.datasets.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, OBS_PREFIX, OBS_STATE, REWARD

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def resolve_delta_timestamps(
    cfg: PreTrainedConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


class LocalTrainingDataset(ConcatDataset):
    """Read original episodes from each local dataset through one training dataset."""

    def __init__(self, datasets: list[LeRobotDataset]):
        super().__init__(datasets)
        first_meta = datasets[0].meta
        stats = aggregate_stats([dataset.meta.stats for dataset in datasets])
        # Compute pooled quantiles from numeric columns without decoding any video.
        for key in (OBS_STATE, ACTION):
            values = np.concatenate(
                [np.stack(dataset.hf_dataset.with_format(None)[key]) for dataset in datasets]
            )
            for percentile, quantile in zip(
                (1, 10, 50, 90, 99), np.percentile(values, (1, 10, 50, 90, 99), axis=0), strict=True
            ):
                stats[key][f"q{percentile:02d}"] = quantile

        self.meta = SimpleNamespace(
            features=first_meta.features,
            camera_keys=first_meta.camera_keys,
            stats=stats,
        )
        self.num_frames = len(self)
        self.num_episodes = sum(dataset.num_episodes for dataset in datasets)


def make_local_training_dataset(cfg: TrainPipelineConfig, image_transforms) -> LocalTrainingDataset:
    dataset_cfg = cfg.dataset
    if not dataset_cfg.roots or dataset_cfg.root is not None:
        raise ValueError("Provide non-empty dataset.roots without dataset.root.")
    if cfg.policy.type != "pi05" or cfg.use_rabc or dataset_cfg.streaming or dataset_cfg.episodes is not None:
        raise ValueError("dataset.roots supports non-streaming PI05 training on full datasets without RA-BC.")

    roots = [Path(root).resolve() for root in dataset_cfg.roots]
    if len(set(roots)) != len(roots):
        raise ValueError("dataset.roots must contain distinct paths.")
    for root in roots:
        if not (root / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"Missing local dataset metadata in {root}")

    metadata = [
        LeRobotDatasetMetadata(dataset_cfg.repo_id, root=root, revision=dataset_cfg.revision)
        for root in roots
    ]
    validate_all_metadata(metadata)
    datasets = [
        LeRobotDataset(
            dataset_cfg.repo_id,
            root=meta.root,
            delta_timestamps=resolve_delta_timestamps(cfg.policy, meta),
            image_transforms=image_transforms,
            revision=dataset_cfg.revision,
            video_backend=dataset_cfg.video_backend,
            tolerance_s=cfg.tolerance_s,
        )
        for meta in metadata
    ]
    return LocalTrainingDataset(datasets)


def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | StreamingLeRobotDataset | LocalTrainingDataset:
    """Build the training dataset and configure its image transforms and action windows."""
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if cfg.dataset.roots is not None:
        dataset = make_local_training_dataset(cfg, image_transforms)
    elif isinstance(cfg.dataset.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        delta_timestamps = resolve_delta_timestamps(cfg.policy, ds_meta)
        if not cfg.dataset.streaming:
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                tolerance_s=cfg.tolerance_s,
            )
        else:
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset
