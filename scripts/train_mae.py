#!/usr/bin/env python
"""Continued VideoMAE pretraining of the ViT-S student under one sampler arm (prereg §7).

Identical across arms: tube mask 0.9 (official generator), 16 frames, 160 px, norm-pix MAE loss,
AdamW (0.9, 0.95; wd 0.05 on weight matrices), peak LR, linear warm-up then cosine to 1e-6, batch,
steps, fp16 autocast + GradScaler. Only the sampler (pi_a | pi_star | pi_ctrl) differs.

Determinism and resume: sample i (global index = step * batch + j) is a pure function of
(seed, i): window, crop position, flip and mask all come from rng([seed, i]). A resumed run
therefore sees exactly the samples it would have seen. `ckpt_last.pt` (model, optimiser, scaler,
step) is written every --ckpt-every steps and at shutdown; checkpoints at 25/50/75/100% are kept.

Spatial crop: a 180 x 180 square (full height) at a uniform horizontal position, resized to 160,
random horizontal flip. No box labels are used anywhere (label-free beyond episode timestamps).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from permahorizon.intervention.samplers import Sampler, Seq
from permahorizon.intervention.student import load_student
from permahorizon.recipes.masks.vendor.videomae_masking_generator import TubeMaskingGenerator
from permahorizon.utils.runtime import TimeBudget, atomic_write

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Windows(torch.utils.data.Dataset):
    def __init__(self, a, frames_path, index, episodes):
        self.a = a
        self.frames_path = frames_path
        self.frames = None
        idx = index.set_index(["seq", "frame"]).row
        self.row = {k: v for k, v in idx.items()}
        seqs = [Seq(s, int(g.frame.max()), float(g.fps.iloc[0])) for s, g in index.groupby("seq")]
        self.sampler = Sampler(a.arm, seqs, episodes, a.seed, n_frames=a.frames)
        g = a.size // 16
        self.maskgen = TubeMaskingGenerator((a.frames // 2, g, g), a.mask_ratio)

    def __len__(self):
        return self.a.steps * self.a.batch

    def __getitem__(self, i):
        if self.frames is None:  # open lazily in each worker
            self.frames = np.load(self.frames_path, mmap_mode="r")
        rng = np.random.default_rng([self.a.seed, int(i)])
        self.sampler.rng = rng
        seq, fr = self.sampler()
        rows = [self.row[(seq, int(f))] for f in fr]
        x = torch.from_numpy(np.ascontiguousarray(self.frames[rows]))      # (T, 180, 320, 3)
        x0 = int(rng.integers(0, x.shape[2] - x.shape[1] + 1))
        x = x[:, :, x0:x0 + x.shape[1]].permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=(self.a.size, self.a.size), mode="bilinear", antialias=True, align_corners=False)
        if rng.random() < 0.5:
            x = x.flip(-1)
        x = (x - MEAN) / STD
        np.random.seed(int(rng.integers(2**31)))  # official generator draws from np.random
        m = torch.from_numpy(self.maskgen()).bool()
        return x, m


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["pi_a", "pi_star", "pi_ctrl"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--mask-ratio", type=float, default=0.9)
    ap.add_argument("--data", required=True, help="dir with frames.npy, index.parquet, pool_episodes.parquet")
    ap.add_argument("--init", required=True, help="official ViT-S K400-1600 checkpoint (.pth)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--stop-at", type=float, default=1.0, help="fraction of --steps to run (pilot: 0.5)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--time-budget-h", type=float, default=float(os.environ.get("PH_TIME_BUDGET_H", 0) or 0) or None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    budget = TimeBudget(a.time_budget_h)
    data = Path(a.data)
    ds = Windows(a, data / "frames.npy", pd.read_parquet(data / "index.parquet"),
                 pd.read_parquet(data / "pool_episodes.parquet"))
    model = load_student(a.init, a.size, a.frames).to(a.device).train()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler()
    step = 0
    last = out / "ckpt_last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    stop = int(round(a.steps * a.stop_at))
    keep = {int(round(a.steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    sub = torch.utils.data.Subset(ds, range(step * a.batch, stop * a.batch))
    dl = torch.utils.data.DataLoader(sub, batch_size=a.batch, num_workers=a.workers, shuffle=False,
                                     pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
                                     prefetch_factor=4 if a.workers > 0 else None)

    held = None
    if (data / "held_clips.npy").exists():
        hc = torch.from_numpy(np.load(data / "held_clips.npy")).permute(0, 1, 4, 2, 3).float().div(255)
        held = ((hc - MEAN[None]) / STD[None], torch.from_numpy(np.load(data / "held_masks.npy")))

    @torch.no_grad()
    def held_loss():
        """Health monitor: norm-pix loss on fixed held-out clips with fixed masks (never trained on)."""
        if held is None:
            return None
        model.eval()
        ls = []
        for i in range(0, len(held[0]), 16):
            with torch.autocast("cuda", dtype=torch.float16):
                ls.append(model(pixel_values=held[0][i:i + 16].to(a.device),
                                bool_masked_pos=held[1][i:i + 16].to(a.device)).loss.item())
        model.train()
        return float(np.mean(ls))

    hl_path = out / "held_loss.json"
    hl = json.loads(hl_path.read_text()) if hl_path.exists() else {}
    if "0" not in hl:
        hl["0"] = held_loss()
        hl_path.write_text(json.dumps(hl))

    def save(path):
        with atomic_write(path) as f:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "config": vars(a)}, f)

    t0, losses, n_nonfinite = time.time(), [], 0
    for x, m in dl:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        x, m = x.to(a.device, non_blocking=True), m.to(a.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(pixel_values=x, bool_masked_pos=m).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        lv = loss.item()
        if not math.isfinite(lv):
            n_nonfinite += 1
            if n_nonfinite > 50:
                raise RuntimeError("loss non-finite for > 50 steps")
        losses.append(lv)
        if step % 100 == 0:
            el = time.time() - t0
            rate = len(losses) * a.batch / el
            prog = {"arm": a.arm, "seed": a.seed, "step": step, "of": stop, "loss": float(np.mean(losses[-100:])),
                    "clips_per_s": round(rate, 1), "eta_h": round((stop - step) * a.batch / rate / 3600, 2),
                    "lr": lr_at(step, a), "nonfinite": n_nonfinite}
            (out / "progress.json").write_text(json.dumps(prog))
            print(json.dumps(prog), flush=True)
        if step in keep:
            torch.save({k: v.half() for k, v in model.state_dict().items()}, out / f"weights_step{step}.pt")
            hl[str(step)] = held_loss()
            hl_path.write_text(json.dumps(hl))
            print(json.dumps({"held_loss": hl}), flush=True)
        if step % a.ckpt_every == 0 or step >= stop or budget.expired():
            save(last)
        if step >= stop or budget.expired():
            break
    (out / "done.json").write_text(json.dumps({"step": step, "stop": stop, "complete": step >= stop,
                                               "wall_s": time.time() - t0, "nonfinite": n_nonfinite}))


if __name__ == "__main__":
    main()
