#!/bin/sh
# Amendment 1 dev items for V-JEPA v1 (local): S-ctrl on m2/m4/k400; mask-index 1 on m2/k400 (R4); R5 diagnostics m2/m4.
set -u
for spec in vjepa-vitl16:m2 vjepa-vitl16:m4 vjepa-vitl16:k400 vjepa-vitl16-mi1:m2 vjepa-vitl16-mi1:k400; do
  m=${spec%%:*}; w=${spec##*:}
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-a1-$m-$w" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/run_readout.py --model $m --window $w --split dev --sctrl --tag _a1 > results/E4a1_${m}_${w}.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/${m}_a1/$w/dev --result "dev rows + S-ctrl (Amendment 1)"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4a1_${m}_${w}.log --result "see log"
  fi
done
for w in m2 m4; do
  RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-r5-vjepa-vitl16-$w" --machine laptop)
  if .venv/bin/python scripts/e4_ablation_diag.py --model vjepa-vitl16 --window $w > results/E4r5_vjepa-vitl16_$w.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/E4/ablation_diag/vjepa-vitl16_$w.json --result "R5"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4r5_vjepa-vitl16_$w.log --result "see log"
  fi
done
