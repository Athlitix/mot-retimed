#!/bin/sh
# Amendment 3 item 8: S-ctrl on dev for the step-0 student and the pilot arms (labels only; no paper number).
set -u
for m in vits-step0 pilot-pi_star-s0-20k pilot-pi_ctrl-s0-20k; do
  for w in m4 m2 m8; do
    RUN=$(.venv/bin/python scripts/track.py start --exp E4 --name "dev-a3-sctrl-$m-$w" --machine laptop)
    if .venv/bin/python scripts/run_readout.py --model checkpoints/students_hf/$m --window $w --split dev --sctrl --tag _a1 > results/E4a3_${m}_${w}.log 2>&1; then
      .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout/${m}_a1/$w/dev --result "student S-ctrl (A3 item 8)"
    else
      .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E4a3_${m}_${w}.log --result "see log"
    fi
  done
done
