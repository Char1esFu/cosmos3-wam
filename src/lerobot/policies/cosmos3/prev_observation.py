"""Closed-loop tactile window (UniVTAC extension): every training sample also carries the observation of its episode
k frames earlier (the last plan; k drawn per sample from `tactile_pred_from`), loaded like a deploy observation (the current camera frame, the tactile history,
the current state; no action), so the policy can sample the plan the model would have made there
(`Cosmos3Policy.tactile_window_inputs`). See docs/closed_loop_tactile_plan.md.
"""

import copy
import random
from typing import Any

import torch

from lerobot.utils.constants import ACTION


class PrevObservationDataset(torch.utils.data.Dataset):
    """
    `dataset[idx]` plus `"cosmos3_prev"` (the observation k frames earlier in the same episode, k drawn from `ks`;
    the episode's first frame when the sample is closer than k to the start), `"cosmos3_prev_k"` (k) and
    `"cosmos3_prev_valid"` (False in that case). Other attributes are those of the wrapped dataset.
    """

    def __init__(self, dataset: Any, prev_dataset: Any, ks: list[int]):
        self.dataset, self.prev_dataset, self.ks = dataset, prev_dataset, list(ks)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getattr__(self, name: str) -> Any:
        # Not the dunder methods: the DataLoader calls `__getitems__` when the dataset has one, which would fetch
        # from the wrapped dataset and skip the earlier observation.
        if name in ("dataset", "prev_dataset", "ks") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitems__(self, indices: list[int]) -> list[dict]:
        return [self[idx] for idx in indices]

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]
        frame = int(item["frame_index"])
        k = random.choice(self.ks)
        prev = self.prev_dataset[idx - min(k, frame)]  # frames of an episode are contiguous
        prev = {key: value for key, value in prev.items() if not key.startswith(ACTION)}
        item["cosmos3_prev"] = prev
        item["cosmos3_prev_k"] = torch.tensor(k)
        item["cosmos3_prev_valid"] = torch.tensor(frame >= k)
        return item


def wrap_with_prev_observation(dataset: Any, config: Any) -> Any:
    """The dataset wrapped with the observation of the last plan (`tactile_pred_from` frames earlier) when the policy config samples its
    own predictions for the closed-loop window (`tactile_innovation` and `tactile_pred_self_p` > 0), else as is."""
    if not getattr(config, "tactile_innovation", False) or getattr(config, "tactile_pred_self_p", 0.0) <= 0:
        return dataset
    fps = dataset.meta.fps
    delta_timestamps = {}
    for key in dataset.meta.features:
        indices = config.prev_observation_delta_indices_for_key(key) if key.startswith("observation.image") else None
        if indices is not None:
            delta_timestamps[key] = [i / fps for i in indices]
    prev = copy.copy(dataset)
    prev.delta_timestamps = delta_timestamps
    prev.reader = None  # rebuilt lazily with these offsets
    return PrevObservationDataset(dataset, prev, config.tactile_pred_from)
