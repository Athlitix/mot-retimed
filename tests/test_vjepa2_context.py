"""Leak-free V-JEPA 2 context path (ARCHITECTURE §3.4). Needs the cached HF weights + a GPU."""
import pytest
import torch

hub = pytest.importorskip("huggingface_hub")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
try:
    hub.hf_hub_download("facebook/vjepa2-vitl-fpc64-256", "model.safetensors", local_files_only=True)
except Exception:
    pytest.skip("V-JEPA 2-L weights not cached", allow_module_level=True)

from permahorizon.readout.adapters.vjepa2 import VJEPA2Adapter, encode_context, encode_full


@pytest.fixture(scope="module")
def ad():
    return VJEPA2Adapter(dtype=torch.float16)


def _clip(T=16):
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, T, 3, 256, 256, generator=g)


def _tube(T=16, t0=4, t1=12, h=(5, 9), w=(6, 10)):
    """token ids of a box tube: tubelet index in [t0/2, t1/2), rows h, cols w (16x16 grid)."""
    ids = [tt * 256 + r * 16 + c for tt in range(t0 // 2, t1 // 2)
           for r in range(*h) for c in range(*w)]
    return torch.tensor(ids)


def test_full_context_equals_encoder(ad):
    clip = _clip().to("cuda", torch.float16)
    n = 8 * 256
    full = encode_full(ad.context_encoder, clip).float()
    ctx = encode_context(ad.context_encoder, clip, torch.arange(n, device="cuda")[None]).float()
    assert torch.nn.functional.cosine_similarity(full, ctx, dim=-1).min() > 0.999


def test_context_path_ignores_target_pixels(ad):
    clip = _clip()
    tgt = _tube()
    ctx = torch.tensor(sorted(set(range(8 * 256)) - set(tgt.tolist())))
    clip2 = clip.clone()
    clip2[:, 4:12, :, 5 * 16:9 * 16, 6 * 16:10 * 16] = torch.randn_like(
        clip2[:, 4:12, :, 5 * 16:9 * 16, 6 * 16:10 * 16])
    p1 = ad.predict(clip, ctx[None], tgt[None]).float()
    p2 = ad.predict(clip2, ctx[None], tgt[None]).float()
    assert torch.allclose(p1, p2, atol=1e-3), (p1 - p2).abs().max()
    l1 = ad.predict_leaky(clip, ctx[None], tgt[None]).float()
    l2 = ad.predict_leaky(clip2, ctx[None], tgt[None]).float()
    assert (l1 - l2).abs().max() > 1e-2  # the HF default path leaks the hidden pixels


def test_hf_encoder_is_online_not_ema():
    """The HF port's encoder equals original/model.pth['encoder'] (online), not 'target_encoder' (EMA)."""
    from transformers import VJEPA2Model

    from permahorizon.readout.adapters.vjepa2 import convert_official_encoder
    try:
        p = hub.hf_hub_download("facebook/vjepa2-vitl-fpc64-256", "original/model.pth", local_files_only=True)
    except Exception:
        pytest.skip("original checkpoint not cached")
    m = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    hf = m.encoder.state_dict()
    k = "layer.10.attention.query.weight"
    assert torch.equal(convert_official_encoder(ck["encoder"], hf, m.config)[k], hf[k])
    assert not torch.equal(convert_official_encoder(ck["target_encoder"], hf, m.config)[k], hf[k])
