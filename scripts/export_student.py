#!/usr/bin/env python
"""Export intervention students as HF VideoMAEForPreTraining dirs (160 or 224 px, 16 f) for run_readout:
step-0 (the converted ViT-S K400-1600 checkpoint) or a trained arm's weights_step<k>.pt."""
import argparse
from pathlib import Path

import torch

from permahorizon.intervention.student import load_student

ap = argparse.ArgumentParser()
ap.add_argument("--init", default="checkpoints/student/vits_k400_1600.pth")
ap.add_argument("--weights", help="weights_step<k>.pt of a trained arm (fp16 state dict); omit for step 0")
ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=160, choices=[160, 224], help="read-out resolution (Amendment 4)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
m = load_student(a.init, a.size, 16)
if a.weights:
    sd = {k: v.float() for k, v in torch.load(a.weights, map_location="cpu").items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("position_embeddings" in k for k in missing), (missing, unexpected)
m.save_pretrained(a.out)
print("saved", a.out)
