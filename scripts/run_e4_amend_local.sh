#!/bin/sh
# Amendment 1 dev runs that fit next to the pilot training (VideoMAE-B-short; DINOv2): S-ctrl rows + m8 (R1, R6).
set -u
for spec in videomae-base-short:m2 videomae-base-short:m4 videomae-base-short:k400 videomae-base-short:m8 dinov2-base:m2 dinov2-base:m4; do
  m=${spec%%:*}; w=${spec##*:}
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-a1-$m-$w" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/run_readout.py --model $m --window $w --split dev --sctrl --tag _a1 > results/E4a1_${m}_${w}.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/${m}_a1/$w/dev --result "dev rows + S-ctrl (Amendment 1)"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4a1_${m}_${w}.log --result "see log"
  fi
done
