#!/bin/sh
# Amendment 1 item 7 (R5) A-ablated diagnostics, VideoMAE-B-short m2/m4 (V-JEPA v1 after the pilot).
set -u
for spec in videomae-base-short:m2 videomae-base-short:m4; do
  m=${spec%%:*}; w=${spec##*:}
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-r5-$m-$w" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/e4_ablation_diag.py --model $m --window $w > results/E4r5_${m}_${w}.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/E4/ablation_diag/${m}_${w}.json --result "R5 ablated-baseline diagnostics"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4r5_${m}_${w}.log --result "see log"
  fi
done
