#!/bin/sh
# E4 protocol validation on the dev split (local 3060). One tracked run per (model, window).
set -u
for spec in dinov2-base:m2 dinov2-base:m4 videomae-base-short:m2 videomae-base-short:m4 videomae-base-short:k400 \
            vjepa-vitl16:m2 vjepa-vitl16:m4 vjepa-vitl16:k400 vjepa2-vitl:m2 vjepa2-vitl:m4; do
  m=${spec%%:*}; w=${spec##*:}
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-$m-$w" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/run_readout.py --model $m --window $w --split dev > results/E4_${m}_${w}.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/$m/$w/dev --result "dev rows written"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4_${m}_${w}.log --result "see log"
  fi
done
