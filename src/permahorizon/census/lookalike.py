"""DINOv2-B crop features, h_app and look-alike sets (ARCHITECTURE §3.2 rule frozen 2026-10-19;
METRICS §3 h_app).

For episode e (identity A, last seen at f_d, back at f_r) the candidates are A plus every other GT
identity visible at f_r. p(c) = softmax_c( cos(phi(A @ f_d), phi(c @ f_r)) / T ) with phi = DINOv2-B
CLS feature of the box crop, T calibrated by ECE on short (Δ < 0.2 s) *pool* episodes.
  h_app      = entropy of p in bits (model-independent appearance ambiguity)
  B_e        = radius candidates ∪ top-3 non-A candidates by p
  candidate B = argmax_{c in B_e \\ {A}} p(c)
"""
from __future__ import annotations

import numpy as np
import torch

CROP_HW = (224, 112)  # DINOv2 patch 14 -> 16 x 8 tokens; person boxes are tall
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop(img: np.ndarray, box, hw=CROP_HW, pad: float = 0.0) -> np.ndarray:
    import cv2
    H, W = img.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, np.floor(x - pad * w))), int(max(0, np.floor(y - pad * h)))
    x1, y1 = int(min(W, np.ceil(x + w * (1 + pad)))), int(min(H, np.ceil(y + h * (1 + pad))))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((*hw, 3), np.uint8)
    return cv2.resize(img[y0:y1, x0:x1], (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


class DinoFeat:
    def __init__(self, model_id: str = "facebook/dinov2-base", device: str = "cuda"):
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    @torch.no_grad()
    def __call__(self, crops: np.ndarray, bs: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(crops), bs):
            x = (crops[i:i + bs].astype(np.float32) / 255 - MEAN) / STD
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device, torch.float16)
            h = self.model(pixel_values=x).last_hidden_state[:, 0].float()
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def softmax_entropy(sims: np.ndarray, T: float) -> tuple[np.ndarray, float]:
    z = sims / T
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    h = float(-(p * np.log2(np.clip(p, 1e-12, None))).sum())
    return p, h


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def calibrate_T(sim_lists: list[np.ndarray], grid=np.geomspace(0.005, 0.5, 60)) -> tuple[float, float]:
    """sim_lists: per episode, cosine sims with index 0 = the true identity A. Returns (T, ECE)."""
    best = (None, np.inf)
    for T in grid:
        conf, correct = [], []
        for s in sim_lists:
            p, _ = softmax_entropy(s, T)
            conf.append(p.max())
            correct.append(p.argmax() == 0)
        e = ece(np.array(conf), np.array(correct, float))
        if e < best[1]:
            best = (float(T), e)
    return best
