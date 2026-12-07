"""V-JEPA v1 (ViT-L/16, 224 px, 16 frames) via the official code vendored in third_party/jepa
(CC-BY-NC-4.0). The official encoder drops masked tokens at the input (`masks=` argument), so the
context path has no leak. Targets: the EMA target encoder on the full composite clip, layer-normed
as in training. Predictor mask token index 0 (the short-range 8-block mask config, the closer
match to object-sized targets) [decision 2026-10-19].

Only 16-frame windows are supported (absolute 3D sin-cos position embeddings for 16 frames)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "third_party" / "jepa"))
from src.models.predictor import vit_predictor  # noqa: E402
from src.models.vision_transformer import vit_large  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
CKPT = ROOT / "checkpoints" / "vjepa1" / "vitl16.pth.tar"


def _clean(sd):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


class VJEPA1Scorer:
    family = "vjepa"
    tubelet = 2
    patch = 16
    input_size = 224
    grid = 14

    def __init__(self, ckpt: str | Path = CKPT, device: str = "cuda", dtype=torch.float16, mask_index: int = 0):
        self.id = "vjepa-vitl16"
        self.device, self.dtype, self.mask_index = device, dtype, mask_index
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        kw = dict(img_size=224, num_frames=16, tubelet_size=2, uniform_power=True)
        self.context = vit_large(**kw)
        self.target_enc = vit_large(**kw)
        self.pred = vit_predictor(img_size=224, num_frames=16, tubelet_size=2, embed_dim=1024,
                                  predictor_embed_dim=384, depth=12, num_heads=16, uniform_power=True,
                                  use_mask_tokens=True, num_mask_tokens=2, zero_init_mask_tokens=True)
        for m, k in ((self.context, "encoder"), (self.target_enc, "target_encoder"), (self.pred, "predictor")):
            missing, unexpected = m.load_state_dict(_clean(ck[k]), strict=False)
            assert not missing and not unexpected, (k, missing[:4], unexpected[:4])
            m.to(device, dtype).eval()

    def prep(self, frames) -> torch.Tensor:
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = (x[None] - MEAN) / STD                       # (1, T, C, H, W)
        return x.permute(0, 2, 1, 3, 4).to(self.device, self.dtype)  # official layout (B, C, T, H, W)

    @torch.no_grad()
    def _targets(self, x, tgt):
        z = self.target_enc(x).float()
        z = F.layer_norm(z, (z.shape[-1],))
        return z[0, tgt]

    @torch.no_grad()
    def s_on(self, xa, xb, hide, score) -> float:
        h = torch.from_numpy(hide).to(self.device)
        tgt = torch.nonzero(torch.from_numpy(score).to(self.device)).squeeze(1)
        ctx = torch.nonzero(~h).squeeze(1)
        za, zb = self._targets(xa, tgt), self._targets(xb, tgt)
        c = self.context(xa, masks=[ctx[None]])
        zh = self.pred(c, None, [ctx[None]], [tgt[None]], mask_index=self.mask_index)[0].float()
        return float(F.cosine_similarity(zh, za, -1).mean() - F.cosine_similarity(zh, zb, -1).mean())

    @torch.no_grad()
    def score(self, wa, wb, post_tok, pre_tok) -> dict:
        assert wa.shape[0] == 16, "V-JEPA v1 supports 16-frame windows only"
        xa, xb = self.prep(wa), self.prep(wb)
        post = torch.from_numpy(post_tok.reshape(-1)).to(self.device)
        pre = torch.from_numpy(pre_tok.reshape(-1)).to(self.device) & ~post
        tgt = torch.nonzero(post).squeeze(1)
        za, zb = self._targets(xa, tgt), self._targets(xb, tgt)
        res = {}
        for cond, hide in (("full", post), ("abl", post | pre)):
            ctx = torch.nonzero(~hide).squeeze(1)
            c = self.context(xa, masks=[ctx[None]])
            zh = self.pred(c, None, [ctx[None]], [tgt[None]], mask_index=self.mask_index)[0].float()
            res[f"s_{cond}"] = float(F.cosine_similarity(zh, za, -1).mean() - F.cosine_similarity(zh, zb, -1).mean())
        if pre.any():
            fa, fb = self.target_enc(xa)[0].float(), self.target_enc(xb)[0].float()
            q = fa[pre].mean(0)
            res["enc_ctx"] = float(F.cosine_similarity(q, fa[post].mean(0), 0) - F.cosine_similarity(q, fb[post].mean(0), 0))
        else:
            res["enc_ctx"] = float("nan")
        res["enc_pf"] = float("nan")
        return res
