#!/bin/sh
# E14 fix-up: DanceTrack BoT-SORT first ran without frames (6- vs 8-digit names); discard and re-run those outputs.
ARC=../../ARC-SORT
while ! grep -q E14_ALL_DONE results/E14_driver.log; do sleep 30; done
for c in nominal retimed placebo; do
  rm -rf results/E14/dancetrack/$c/botsort
  (RUN=$(.venv/bin/python scripts/track.py start --exp E14 --name "dancetrack-$c-botsort-rerun" --machine laptop --note "first run read no frames (8-digit names); outputs discarded")
   if PYTHONPATH=$ARC $ARC/arcsort-env/bin/python scripts/e14_tracker_retime.py --dataset dancetrack --cond $c --trackers botsort > results/E14_dancetrack_${c}_botsort.log 2>&1; then
     .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/E14/dancetrack/$c/botsort --result "rerun ok"
   else .venv/bin/python scripts/track.py finish $RUN --status failed --outputs results/E14_dancetrack_${c}_botsort.log --result "see log"; fi) &
done
wait
echo E14_FIX_DONE
