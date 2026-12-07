"""V-JEPA 2 adapter with a leak-free context path (ARCHITECTURE §3.4, Advisor review v1 #1).

HF `VJEPA2Encoder` encodes the full clip and `VJEPA2Model` applies `context_mask` to the encoder
*outputs*, so context tokens have already attended to the masked reappearance tube. Here the
context pass drops masked tokens right after patch embedding, before layer 1, with RoPE positions
taken from the kept indices — the way the official training code masks the context encoder input.

Weights (verified 2026-10-19, tests/test_vjepa2_context.py): the HF port's encoder is bit-identical
to the **online** encoder (`original/model.pth["encoder"]`); the EMA target encoder ships only in
`original/model.pth["target_encoder"]` (max |Δw| ≈ 0.015). Default: online encoder for context and
targets (all frozen rows). `target_weights="ema"` takes the targets from the EMA encoder, as in
training (prereg §4 sensitivity, Amendment 2).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import VJEPA2Model
from transformers.models.vjepa2.modeling_vjepa2 import apply_masks


@dataclass
class VJEPA2Spec:
    hf_id: str = "facebook/vjepa2-vitl-fpc64-256"
    native_frames: int = 64
    native_fps: float = 4.0  # V-JEPA 2 samples 64 frames at 4 fps [verify per phase]
    input_size: int = 256
    tubelet: int = 2
    patch: int = 16


def encode_context(encoder, pixel_values_videos: torch.Tensor, ctx_idx: torch.Tensor) -> torch.Tensor:
    """Encode only the context tokens.

    pixel_values_videos: (B, T, C, H, W); ctx_idx: (B, N_ctx) long, token indices to keep,
    in the encoder's (t, h, w) raster order. Returns (B, N_ctx, D)."""
    h = encoder.embeddings(pixel_values_videos)
    h = apply_masks(h, [ctx_idx])
    for layer in encoder.layer:
        h = layer(h, position_mask=ctx_idx)[0]
    return encoder.layernorm(h)


def encode_full(encoder, pixel_values_videos: torch.Tensor) -> torch.Tensor:
    return encoder(pixel_values_videos=pixel_values_videos).last_hidden_state


class VJEPA2Adapter:
    family = "vjepa2"
    has_predictive_head = True

    def __init__(self, spec: VJEPA2Spec | None = None, device: str = "cuda",
                 dtype: torch.dtype = torch.float16, context_weights: str = "hf",
                 attn_impl: str = "sdpa", target_weights: str = "hf"):
        self.spec = spec or VJEPA2Spec()
        self.id = self.spec.hf_id.split("/")[-1]
        self.device, self.dtype = device, dtype
        self.model = VJEPA2Model.from_pretrained(self.spec.hf_id, torch_dtype=dtype,
                                                 attn_implementation=attn_impl).to(device).eval()
        self.target_encoder = self.model.encoder
        self.context_encoder = self.model.encoder
        if target_weights == "ema":
            self.target_encoder = self._load_official_encoder("target_encoder")
        self.context_weights, self.target_weights = context_weights, target_weights

    def _load_official_encoder(self, key: str = "target_encoder"):
        import copy

        from huggingface_hub import hf_hub_download
        path = hf_hub_download(self.spec.hf_id, "original/model.pth")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        enc = copy.deepcopy(self.model.encoder)
        sd = convert_official_encoder(ck[key], enc.state_dict(), self.model.config)
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        return enc.to(self.device, self.dtype).eval()

    @property
    def grid(self) -> tuple[int, int]:
        g = self.spec.input_size // self.spec.patch
        return g, g

    mask_index: int = 1  # HF VJEPA2PredictorEmbeddings default (Amendment 1, item 6)

    @torch.no_grad()
    def _predictor(self, dense, ctx_idx, tgt_idx):
        """VJEPA2Predictor.forward with an explicit mask-token index (HF hard-codes the default 1)."""
        pr = self.model.predictor
        from transformers.models.vjepa2.modeling_vjepa2 import apply_masks as am
        enc = am(dense, [ctx_idx])
        n_ctx = enc.shape[1]
        h, pm = pr.embeddings(enc, [ctx_idx], [tgt_idx], mask_index=self.mask_index)
        order = torch.argsort(pm, dim=1)
        h, pm = pr.sort_tokens(h, pm, order)
        for layer in pr.layer:
            h = layer(h, pm)[0]
        h = pr.layernorm(h)
        h = pr.unsort_tokens(h, order)[:, n_ctx:]
        return pr.proj(h)

    @torch.no_grad()
    def predict(self, clip: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """Predictions at tgt_idx from the context-only encoding of clip. (B, N_tgt, D)."""
        clip = clip.to(self.device, self.dtype)
        ctx = encode_context(self.context_encoder, clip, ctx_idx.to(self.device))
        n = ctx_idx.shape[1]
        # predictor.forward re-applies context_mask to its input; give it a dense tensor whose
        # rows at ctx_idx are the context encodings (the other rows are never read)
        B, D = ctx.shape[0], ctx.shape[-1]
        N_all = int(max(ctx_idx.max(), tgt_idx.max())) + 1
        dense = torch.zeros(B, N_all, D, device=ctx.device, dtype=ctx.dtype)
        dense.scatter_(1, ctx_idx.to(self.device).unsqueeze(-1).expand(-1, n, D), ctx)
        return self._predictor(dense, ctx_idx.to(self.device), tgt_idx.to(self.device))

    @torch.no_grad()
    def predict_leaky(self, clip: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """The HF default path (full-clip encoder). Only for the E0 leak test."""
        clip = clip.to(self.device, self.dtype)
        out = self.model(pixel_values_videos=clip, context_mask=[ctx_idx.to(self.device)],
                         target_mask=[tgt_idx.to(self.device)])
        return out.predictor_output.last_hidden_state

    @torch.no_grad()
    def target(self, clip: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """Target-encoder features at tgt_idx from a full-clip pass, layer-normed as in training."""
        z = encode_full(self.target_encoder, clip.to(self.device, self.dtype))
        z = F.layer_norm(z.float(), (z.shape[-1],))
        return apply_masks(z, [tgt_idx.to(self.device)])

    @torch.no_grad()
    def encode(self, clip: torch.Tensor) -> torch.Tensor:
        return encode_full(self.target_encoder, clip.to(self.device, self.dtype))


def convert_official_encoder(og: dict, hf_sd: dict, config) -> dict:
    """Map an official V-JEPA 2 encoder state dict (`module.backbone.*`) onto HF key names.
    Mirrors transformers' convert_vjepa2_to_hf.convert_encoder_keys (qkv split, renames)."""
    out = {}
    for k, v in og.items():
        k = k.replace("module.", "").replace("backbone.", "")
        if k.startswith("pos_embed"):
            continue
        if k.startswith("patch_embed."):
            out["embeddings.patch_embeddings." + k[len("patch_embed."):]] = v
            continue
        if k.startswith("norm."):
            out["layernorm." + k[len("norm."):]] = v
            continue
        if k.startswith("blocks."):
            k = "layer." + k[len("blocks."):]
            k = k.replace(".attn.", ".attention.")
            if ".attention.qkv." in k:
                pre, suf = k.split(".attention.qkv.")
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{pre}.attention.query.{suf}"] = q
                out[f"{pre}.attention.key.{suf}"] = kk
                out[f"{pre}.attention.value.{suf}"] = vv
                continue
            out[k] = v
    return {k: out[k] for k in hf_sd if k in out} | {k: v for k, v in out.items() if k not in hf_sd}


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


class VJEPA2Scorer:
    """Two-worlds scoring for V-JEPA 2 (METRICS §2): s = cos(z_hat, z_A) - cos(z_hat, z_B), mean
    over post-tube tokens; z_hat from the leak-free context path (variant "drop", default), or for
    the E0 leak test from a pixel-blanked clip through the full encoder ("blank") or the HF default
    path on world A ("leaky")."""

    family = "vjepa2"
    tubelet = 2
    patch = 16
    input_size = 256

    def __init__(self, adapter: VJEPA2Adapter, variant: str = "drop"):
        self.ad, self.variant = adapter, variant
        self.id = adapter.id + ("" if variant == "drop" else f"-{variant}")
        self.grid = 16

    def _zfull(self, x):
        """Layer-normed target-encoder features of a whole clip, cached per input tensor (the two
        worlds of one episode are encoded once and reused by every condition)."""
        return self._zboth(x)[1]

    def _zboth(self, x):
        """(raw, layer-normed) target-encoder features of a clip, computed once per input tensor."""
        k = id(x)
        if k not in self._zc:
            z = encode_full(self.ad.target_encoder, x.to(self.ad.device, self.ad.dtype))[0].float()
            self._zc[k] = (x, F.layer_norm(z, (z.shape[-1],)), z)
        return self._zc[k][2], self._zc[k][1]

    def prep(self, frames) -> torch.Tensor:
        self._zc = {} if not hasattr(self, "_zc") or len(self._zc) >= 2 else self._zc
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)
        if x.shape[-1] != 256:
            x = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
        return ((x[None] - MEAN) / STD)

    @torch.no_grad()
    def _zhat(self, x, ctx_idx, tgt_idx, blank_tok=None):
        if self.variant == "drop":
            return self.ad.predict(x, ctx_idx[None], tgt_idx[None]).float()
        if self.variant == "blank":
            xb = x.clone()
            g, t = self.grid, self.tubelet
            m = blank_tok.view(-1, g, g)  # (T/t, g, g)
            pix = m.repeat_interleave(t, 0).repeat_interleave(self.patch, 1).repeat_interleave(self.patch, 2)
            xb[0][pix[:, None].expand(-1, 3, -1, -1)] = 0.0
            return self.ad.predict_leaky(xb, ctx_idx[None], tgt_idx[None]).float()
        return self.ad.predict_leaky(x, ctx_idx[None], tgt_idx[None]).float()

    @torch.no_grad()
    def s_on(self, xa, xb, hide, score) -> float:
        h = torch.from_numpy(hide)
        tgt = torch.nonzero(torch.from_numpy(score)).squeeze(1)
        ctx = torch.nonzero(~h).squeeze(1)
        za, zb = self._zfull(xa)[tgt.to(self.ad.device)], self._zfull(xb)[tgt.to(self.ad.device)]
        zh = self._zhat(xa, ctx, tgt, blank_tok=h)[0]
        return float(F.cosine_similarity(zh, za, dim=-1).mean() - F.cosine_similarity(zh, zb, dim=-1).mean())

    @torch.no_grad()
    def score(self, wa, wb, post_tok, pre_tok) -> dict:
        xa, xb = self.prep(wa), self.prep(wb)
        post = torch.from_numpy(post_tok.reshape(-1))
        pre = torch.from_numpy(pre_tok.reshape(-1)) & ~post
        N = post.numel()
        tgt = torch.nonzero(post).squeeze(1)
        za, zb = self._zfull(xa)[tgt.to(self.ad.device)], self._zfull(xb)[tgt.to(self.ad.device)]
        res = {}
        for cond, hide in (("full", post), ("abl", post | pre)):
            ctx = torch.nonzero(~hide).squeeze(1)
            zh = self._zhat(xa, ctx, tgt, blank_tok=hide)[0]
            res[f"s_{cond}"] = float(F.cosine_similarity(zh, za, dim=-1).mean()
                                     - F.cosine_similarity(zh, zb, dim=-1).mean())
        if pre.any():
            fa, fb = self._zboth(xa)[0], self._zboth(xb)[0]  # same encoder as ad.encode, cached
            q = fa[pre.to(fa.device)].mean(0)
            pm = post.to(fa.device)
            res["enc_ctx"] = float(F.cosine_similarity(q, fa[pm].mean(0), dim=0)
                                   - F.cosine_similarity(q, fb[pm].mean(0), dim=0))
        else:
            res["enc_ctx"] = float("nan")
        res["enc_pf"] = float("nan")  # per-frame encoder row computed for VideoMAE/DINOv2 only
        return res
