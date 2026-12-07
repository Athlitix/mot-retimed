#!/bin/sh
# E14: 2 datasets x 3 clocks, 5 trackers each; one tracked run per (dataset, clock), run in parallel.
ARC=../../ARC-SORT
for ds in sportsmot dancetrack; do for c in nominal retimed placebo; do
  (RUN=$(.venv/bin/python scripts/track.py start --exp E14 --name "$ds-$c" --machine laptop)
   if PYTHONPATH=$ARC $ARC/arcsort-env/bin/python scripts/e14_tracker_retime.py --dataset $ds --cond $c > results/E14_${ds}_$c.log 2>&1; then
     .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/E14/$ds/$c --result "$ds $c tracker outputs"
   else
     .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E14_${ds}_$c.log --result "see log"
   fi) &
  sleep 3
done; done
wait
echo E14_ALL_DONE
