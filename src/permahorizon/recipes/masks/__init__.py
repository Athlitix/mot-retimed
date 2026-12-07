"""Mask samplers that call the vendored *official* generators (vendor/, with their licences):
VideoMAE `TubeMaskingGenerator` (CC-BY-NC-4.0) and V-JEPA 2 multiblock `_MaskGenerator` (MIT; the
V-JEPA v1 generator in vendor/jepa_multiblock3d.py uses the same block logic and configs).

Each sampler returns a list of boolean arrays (T', H, W), True = masked (a prediction target). A
V-JEPA window carries one mask per block config (8 short + 2 long blocks); each is a separate
prediction, so the list has two entries. VideoMAE returns a single tube mask.
"""
from __future__ import annotations

import numpy as np

from .vendor.videomae_masking_generator import TubeMaskingGenerator
from .vendor.vjepa2_multiseq_multiblock3d import _MaskGenerator


class TubeSampler:
    def __init__(self, frames: int, grid: int, ratio: float, tubelet: int = 2, seed: int = 0):
        self.shape = (frames // tubelet, grid, grid)
        self.gen = TubeMaskingGenerator(self.shape, ratio)
        self.seed = seed

    def __call__(self, rng: np.random.Generator) -> list[np.ndarray]:
        np.random.seed(int(rng.integers(2**31)))  # the official generator uses np.random
        return [self.gen().reshape(self.shape).astype(bool)]


class MultiblockSampler:
    def __init__(self, frames: int, input_size: int, patch: int, tubelet: int, blocks: list[dict]):
        self.gens = [_MaskGenerator(
            crop_size=(input_size, input_size), num_frames=frames, spatial_patch_size=(patch, patch),
            temporal_patch_size=tubelet, spatial_pred_mask_scale=tuple(b["spatial_scale"]),
            temporal_pred_mask_scale=tuple(b["temporal_scale"]), aspect_ratio=tuple(b["aspect_ratio"]),
            npred=b["num_blocks"]) for b in blocks]
        g = input_size // patch
        self.shape = (frames // tubelet, g, g)

    def __call__(self, rng: np.random.Generator) -> list[np.ndarray]:
        import torch
        torch.manual_seed(int(rng.integers(2**31)))
        out = []
        for gen in self.gens:
            _, pred = gen(1)  # (encoder kept indices, predictor target indices)
            m = np.zeros(int(np.prod(self.shape)), bool)
            m[pred[0].numpy()] = True
            out.append(m.reshape(self.shape))
        return out


def sampler_for(recipe: dict, frames: int):
    m = recipe["mask"]
    if m["family"] == "tube":
        return TubeSampler(frames, m["input"] // m["patch"], m["ratio"], m["tubelet"])
    if m["family"] == "multiblock":
        return MultiblockSampler(frames, m["input"], m["patch"], m["tubelet"], m["blocks"])
    raise ValueError(m["family"])
