#!/bin/sh
# E9 full intervention (prereg §7): 3 arms x 3 seeds x 40,000 steps, local 3060. Seed-0 pi_star/pi_ctrl resume
# from the pilot (identical schedule: the pilot ran --steps 40000 --stop-at 0.5; samples are deterministic).
set -u
for seed in 0 1 2; do
  for arm in pi_star pi_ctrl pi_a; do
    out=checkpoints/intervention/full/$arm-s$seed
    if [ -f $out/done.json ] && grep -q '"complete": true' $out/done.json; then continue; fi
    RUN=$(.venv/bin/python scripts/track.py start --exp E9 --name "train-$arm-s$seed" --machine laptop)
    if .venv/bin/python scripts/train_mae.py --arm $arm --seed $seed --steps 40000 --batch 32 \
        --data data/derived/memmap --init checkpoints/student/vits_k400_1600.pth \
        --out $out --workers 6 --ckpt-every 1000 > results/E9_${arm}_s$seed.log 2>&1; then
      .venv/bin/python scripts/track.py finish $RUN --status ok --outputs $out --result "$(cat $out/held_loss.json)"
    else
      .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E9_${arm}_s$seed.log --result "see log"
    fi
  done
done
