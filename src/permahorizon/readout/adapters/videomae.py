"""VideoMAE (HF VideoMAEForPreTraining) predictive pathway: the decoder's per-patch-normalised pixel
predictions at masked tube tokens (METRICS §2). The HF embeddings drop masked tokens before the
encoder (`embeddings[~bool_masked_pos]`), so there is no context leak.

Scores (positive = favours A's identity):
  s      = MSE(pred, norm-pix target of world B) - MSE(pred, world A), over post-tube tokens
  s_re   = re-encode row (mandatory, R4): predictions are de-normalised with the *average* of the two
           worlds' per-patch mean/std (symmetric, so it cannot prefer either world), written into
           the clip, re-encoded by the (unmasked) encoder, and compared by cosine with each world's
           encoder features at the post-tube tokens.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import VideoMAEForPreTraining

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


class VideoMAEAdapter:
    family = "videomae"
    has_predictive_head = True

    def __init__(self, hf_id: str, device: str = "cuda", dtype=torch.float16, model=None):
        self.id = hf_id.split("/")[-1]
        self.device, self.dtype = device, dtype
        self.model = model if model is not None else VideoMAEForPreTraining.from_pretrained(hf_id, dtype=dtype)
        self.model = self.model.to(device).eval()
        c = self.model.config
        self.input_size, self.patch, self.tubelet = c.image_size, c.patch_size, c.tubelet_size
        self.grid = self.input_size // self.patch

    def prep(self, frames: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", antialias=True,
                          align_corners=False)
        return ((x[None] - MEAN) / STD).to(self.device, self.dtype)

    def _patches(self, x: torch.Tensor) -> torch.Tensor:
        """(1,T,3,H,W) normalised -> (N, tubelet*p*p, 3) in [0,1] pixel space, token order t,h,w."""
        fr = (x.float() * STD.to(x.device) + MEAN.to(x.device))
        B, T, C, H, W = fr.shape
        t, p = self.tubelet, self.patch
        fr = fr.view(B, T // t, t, C, H // p, p, W // p, p).permute(0, 1, 4, 6, 2, 5, 7, 3)
        return fr.reshape(T // t * (H // p) * (W // p), t * p * p, C)

    def _norm(self, patches: torch.Tensor):
        mu = patches.mean(dim=-2, keepdim=True)
        sd = patches.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6
        return ((patches - mu) / sd).flatten(1), mu, sd

    def _unpatch(self, patches: torch.Tensor, T: int) -> torch.Tensor:
        t, p, g = self.tubelet, self.patch, self.grid
        fr = patches.view(1, T // t, g, g, t, p, p, 3).permute(0, 1, 4, 7, 2, 5, 3, 6)
        fr = fr.reshape(1, T, 3, g * p, g * p)
        return ((fr - MEAN.to(fr.device)) / STD.to(fr.device)).to(self.dtype)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.videomae(pixel_values=x).last_hidden_state[0].float()  # (N, D)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Decoder outputs (N_masked, t*p*p*3) at the True positions of mask (flat N)."""
        out = self.model(pixel_values=x, bool_masked_pos=mask[None].to(self.device))
        return out.logits[0].float()

    @torch.no_grad()
    def score(self, wa: np.ndarray, wb: np.ndarray, post_tok: np.ndarray, pre_tok: np.ndarray) -> dict:
        xa, xb = self.prep(wa), self.prep(wb)
        T = xa.shape[1]
        post = torch.from_numpy(post_tok.reshape(-1)).to(self.device)
        pre = torch.from_numpy(pre_tok.reshape(-1)).to(self.device) & ~post
        pa, pb = self._patches(xa), self._patches(xb)
        na, mua, sda = self._norm(pa)
        nb, mub, sdb = self._norm(pb)
        fa, fb = self.encode(xa), self.encode(xb)
        res = {}
        for cond, mask in (("full", post), ("abl", post | pre)):
            pred = self.predict(xa, mask)  # context identical in both worlds
            idx = torch.nonzero(mask).squeeze(1)
            sel = post[idx]  # rows of pred that are post-tube tokens
            p_post = pred[sel]
            ip = idx[sel]
            ta, tb = na[ip], nb[ip]
            res[f"s_{cond}"] = float(((p_post - tb) ** 2).mean() - ((p_post - ta) ** 2).mean())
            # re-encode row: symmetric de-normalisation, then encoder features
            mu = 0.5 * (mua[idx] + mub[idx])
            sd = 0.5 * (sda[idx] + sdb[idx])
            rec = pa.clone()
            rec[idx] = (pred.view(len(idx), -1, 3) * sd + mu).clamp(0, 1).to(rec.dtype)
            fr = self.encode(self._unpatch(rec, T))
            res[f"s_re_{cond}"] = float(F.cosine_similarity(fr[ip], fa[ip], dim=-1).mean()
                                        - F.cosine_similarity(fr[ip], fb[ip], dim=-1).mean())
        res.update(self._enc_side(xa, xb, fa, fb, post, pre_tok))
        return res

    @torch.no_grad()
    def s_on(self, xa, xb, hide: np.ndarray, score: np.ndarray) -> float:
        """MSE_B - MSE_A on per-patch-normalised pixels over `score` tokens, hidden = `hide` (flat bool)."""
        hide_t = torch.from_numpy(hide).to(self.device)
        sc = torch.from_numpy(score).to(self.device)
        pred = self.predict(xa, hide_t)
        idx = torch.nonzero(hide_t).squeeze(1)
        sel = sc[idx]
        na, _, _ = self._norm(self._patches(xa))
        nb, _, _ = self._norm(self._patches(xb))
        ip = idx[sel]
        p = pred[sel]
        return float(((p - nb[ip]) ** 2).mean() - ((p - na[ip]) ** 2).mean())

    @torch.no_grad()
    def _enc_side(self, xa, xb, fa, fb, post, pre_tok) -> dict:
        """g_enc ingredients: NN identity match of pooled post-tube tokens to pooled pre-tube tokens,
        in context (one clip) vs per frame (each frame's tubelet encoded as a static clip)."""
        pre = torch.from_numpy(pre_tok.reshape(-1)).to(self.device)
        if pre.sum() == 0 or post.sum() == 0:
            return {"enc_ctx": float("nan"), "enc_pf": float("nan")}
        q = fa[pre].mean(0)
        ctx = float(F.cosine_similarity(q, fa[post].mean(0), dim=0)
                    - F.cosine_similarity(q, fb[post].mean(0), dim=0))
        # per-frame: static clips of the last pre tubelet frame and the first post tubelet frame
        g2 = self.grid * self.grid
        tp = int(torch.nonzero(pre).max()) // g2
        tq = int(torch.nonzero(post).min()) // g2
        T = xa.shape[1]

        def static(x, t):
            return x[:, t * self.tubelet:t * self.tubelet + 1].expand(-1, T, -1, -1, -1).contiguous()

        sa, sp_a, sp_b = self.encode(static(xa, tp)), self.encode(static(xa, tq)), self.encode(static(xb, tq))
        pm = pre.view(-1, g2)[tp]
        qm = post.view(-1, g2)[tq]
        rows = lambda f, m, t: f.view(-1, g2, f.shape[-1])[t][m].mean(0)  # noqa: E731
        qq = rows(sa, pm, tp)
        pf = float(F.cosine_similarity(qq, rows(sp_a, qm, tq), dim=0)
                   - F.cosine_similarity(qq, rows(sp_b, qm, tq), dim=0))
        return {"enc_ctx": ctx, "enc_pf": pf}
