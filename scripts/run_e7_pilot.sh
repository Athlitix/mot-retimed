#!/bin/sh
# E7 pilot (prereg §7): pi_star and pi_ctrl, seed 0, 20,000 of 40,000 steps (stop-at 0.5), local 3060.
set -u
for arm in pi_star pi_ctrl; do
  RUN=$(.venv/bin/python scripts/track.py start --exp E7 --name "pilot-$arm-s0" --machine laptop)
  if .venv/bin/python scripts/train_mae.py --arm $arm --seed 0 --steps 40000 --stop-at 0.5 --batch 32 \
      --data data/derived/memmap --init checkpoints/student/vits_k400_1600.pth \
      --out checkpoints/intervention/pilot/$arm-s0 --workers 6 --ckpt-every 1000 > results/E7_pilot_$arm.log 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs checkpoints/intervention/pilot/$arm-s0 --result "$(tail -c 300 checkpoints/intervention/pilot/$arm-s0/done.json)"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E7_pilot_$arm.log --result "see log"
  fi
done
