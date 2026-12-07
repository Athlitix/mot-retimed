"""The intervention student: VideoMAE ViT-S/16 K400-1600 pretrain checkpoint (GitHub zoo, with decoder)
converted to HF `VideoMAEForPreTraining`."""
from __future__ import annotations

import torch
from transformers import VideoMAEConfig, VideoMAEForPreTraining

GDRIVE_ID = "1nU-H1u3eJ-VuyCveU7v-WIOcAVxs5Hww"


def vits_config(size: int = 160, frames: int = 16) -> VideoMAEConfig:
    return VideoMAEConfig(image_size=size, num_frames=frames, tubelet_size=2, patch_size=16,
                          hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                          intermediate_size=1536, decoder_hidden_size=192,
                          decoder_num_hidden_layers=4, decoder_num_attention_heads=3,
                          decoder_intermediate_size=768, norm_pix_loss=True, use_mean_pooling=False)


def _block(src: dict, pre: str, dst: str, out: dict) -> None:
    q, k, v = src[f"{pre}.attn.qkv.weight"].chunk(3, 0)
    a = f"{dst}.attention.attention"
    out[f"{a}.query.weight"], out[f"{a}.key.weight"], out[f"{a}.value.weight"] = q, k, v
    out[f"{a}.query.bias"] = src[f"{pre}.attn.q_bias"]
    out[f"{a}.value.bias"] = src[f"{pre}.attn.v_bias"]
    for s, d in (("attn.proj", "attention.output.dense"), ("mlp.fc1", "intermediate.dense"),
                 ("mlp.fc2", "output.dense"), ("norm1", "layernorm_before"), ("norm2", "layernorm_after")):
        out[f"{dst}.{d}.weight"] = src[f"{pre}.{s}.weight"]
        out[f"{dst}.{d}.bias"] = src[f"{pre}.{s}.bias"]


def convert(official: dict, n_enc: int = 12, n_dec: int = 4) -> dict:
    s = official.get("model", official)
    out = {"mask_token": s["mask_token"],
           "videomae.embeddings.patch_embeddings.projection.weight": s["encoder.patch_embed.proj.weight"],
           "videomae.embeddings.patch_embeddings.projection.bias": s["encoder.patch_embed.proj.bias"],
           "videomae.layernorm.weight": s["encoder.norm.weight"], "videomae.layernorm.bias": s["encoder.norm.bias"],
           "encoder_to_decoder.weight": s["encoder_to_decoder.weight"],
           "decoder.norm.weight": s["decoder.norm.weight"], "decoder.norm.bias": s["decoder.norm.bias"],
           "decoder.head.weight": s["decoder.head.weight"], "decoder.head.bias": s["decoder.head.bias"]}
    for i in range(n_enc):
        _block(s, f"encoder.blocks.{i}", f"videomae.encoder.layer.{i}", out)
    for i in range(n_dec):
        _block(s, f"decoder.blocks.{i}", f"decoder.decoder_layers.{i}", out)
    return out


def load_student(path: str, size: int = 160, frames: int = 16) -> VideoMAEForPreTraining:
    m = VideoMAEForPreTraining(vits_config(size, frames))
    sd = convert(torch.load(path, map_location="cpu", weights_only=False))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "position_embeddings" not in k]  # sinusoidal buffers
    assert not missing and not unexpected, (missing, unexpected)
    return m
