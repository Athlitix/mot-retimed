"""DINOv2 E=0 control (METRICS §5 G1). An image model has no temporal context, so its 'predictive
pathway' is per frame: for each post frame, encode the frame with the tube pixels blanked (zero in
normalised space) and read the patch features at the tube tokens; targets are the unblanked
features of each world's frame. Full vs A-ablated context can only differ through a bug or a leak
(the pre-occlusion tube lies in other frames), so g_pred must be 0, and g_enc likewise."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DINOv2Adapter:
    family = "image"
    has_predictive_head = False
    tubelet = 1

    def __init__(self, hf_id: str = "facebook/dinov2-base", device: str = "cuda", dtype=torch.float16):
        self.id = hf_id.split("/")[-1]
        self.device, self.dtype = device, dtype
        self.model = AutoModel.from_pretrained(hf_id, dtype=dtype).to(device).eval()
        self.input_size, self.patch = 224, 14
        self.grid = 16

    def prep(self, frames: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        return ((x - MEAN) / STD).to(self.device, self.dtype)

    @torch.no_grad()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).last_hidden_state[:, 1:].float()  # (T, 256, D)

    @torch.no_grad()
    def s_on(self, xa, xb, hide, score) -> float:
        T = xa.shape[0]
        h = torch.from_numpy(hide.reshape(T, -1)).to(self.device)
        sc = torch.from_numpy(score.reshape(T, -1)).to(self.device)
        pix = F.interpolate(h.view(T, 1, 16, 16).float(), size=(224, 224), mode="nearest").bool()
        zh = self.tokens(xa.masked_fill(pix.expand(-1, 3, -1, -1), 0.0))
        ta, tb = self.tokens(xa), self.tokens(xb)
        return float(F.cosine_similarity(zh[sc], ta[sc], dim=-1).mean() - F.cosine_similarity(zh[sc], tb[sc], dim=-1).mean())

    @torch.no_grad()
    def score(self, wa: np.ndarray, wb: np.ndarray, post_tok: np.ndarray, pre_tok: np.ndarray) -> dict:
        xa, xb = self.prep(wa), self.prep(wb)
        T = xa.shape[0]
        post = torch.from_numpy(post_tok.reshape(T, -1)).to(self.device)
        pre = torch.from_numpy(pre_tok.reshape(T, -1)).to(self.device) & ~post
        ta, tb = self.tokens(xa), self.tokens(xb)
        res = {}
        for cond, m in (("full", post), ("abl", post | pre)):
            pix = m.view(T, 1, 16, 16).float()
            pix = F.interpolate(pix, size=(224, 224), mode="nearest").bool()
            xm = xa.masked_fill(pix.expand(-1, 3, -1, -1), 0.0)
            zh = self.tokens(xm)
            ca = F.cosine_similarity(zh[post], ta[post], dim=-1).mean()
            cb = F.cosine_similarity(zh[post], tb[post], dim=-1).mean()
            res[f"s_{cond}"] = float(ca - cb)
        if pre.any() and post.any():
            q = ta[pre].mean(0)
            d = float(F.cosine_similarity(q, ta[post].mean(0), dim=0) - F.cosine_similarity(q, tb[post].mean(0), dim=0))
            res.update({"enc_ctx": d, "enc_pf": d})
        else:
            res.update({"enc_ctx": float("nan"), "enc_pf": float("nan")})
        return res
