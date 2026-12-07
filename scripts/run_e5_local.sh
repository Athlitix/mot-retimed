#!/bin/sh
# E5 ledger read-outs on the TEST split, local 3060 (prereg §5, Amendment 1 item 10): VideoMAE rows 1-4
# and V-JEPA v1 (row 6), matched windows m2/m4 and each model's native window; S-ctrl recorded on every row.
# Runs only after the amended G1 has passed on dev (checked by the caller); run_readout refuses test
# read-outs unless the prereg-v1 tag exists.
set -u
for spec in videomae-base-short:m2 videomae-base-short:m4 videomae-base-short:k400 \
            videomae-base:m2 videomae-base:m4 videomae-base:k400 \
            videomae-base-short-ssv2:m2 videomae-base-short-ssv2:m4 videomae-base-short-ssv2:ssv2 \
            videomae-base-ssv2:m2 videomae-base-ssv2:m4 videomae-base-ssv2:ssv2 \
            vjepa-vitl16:m2 vjepa-vitl16:m4 vjepa-vitl16:k400 dinov2-base:m2 dinov2-base:m4; do
  m=${spec%%:*}; w=${spec##*:}
  RUN=$(.venv/bin/python scripts/track.py start --exp E5 --name "test-$m-$w" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/run_readout.py --model $m --window $w --split test --sctrl > results/E5_${m}_${w}.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/$m/$w/test --result "test rows + S-ctrl"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E5_${m}_${w}.log --result "see log"
  fi
done
