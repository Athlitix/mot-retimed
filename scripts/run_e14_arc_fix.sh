#!/bin/sh
# E14 fix-up: ARC-SORT plan conditions re-run after the chained set_frame wrapper fix (Advisor E14 review).
ARC=../../ARC-SORT
for ds in sportsmot dancetrack; do for c in retimed placebo; do
  (RUN=$(.venv/bin/python scripts/track.py start --exp E14 --name "$ds-$c-arcsort-rerun" --machine laptop --note "re-run: chained ReID-cache lookup bug in first run")
   if PYTHONPATH=$ARC $ARC/arcsort-env/bin/python scripts/e14_tracker_retime.py --dataset $ds --cond $c --trackers arcsort > results/E14_${ds}_${c}_arcfix.log 2>&1; then
     .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/E14/$ds/$c/arcsort --result "rerun ok"
   else .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E14_${ds}_${c}_arcfix.log --result "see log"; fi) &
  sleep 2
done; done
wait; echo ARCFIX_DONE
