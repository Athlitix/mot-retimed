#!/bin/sh
# Day-14 review R1 + R2 (local): late dev S-ctrl for unlabelled VideoMAE rows; intervention read-outs at 160 px
# (A4 record); inversion guard; full-test m4 rows for the (c) fit. One tracked run per read-out.
set -u
rr() {  # exp name model window split [extra args]
  exp=$1; name=$2; model=$3; win=$4; split=$5; shift 5
  tag=""; case "$*" in *"--tag "*) tag=$(echo "$*" | sed 's/.*--tag \([^ ]*\).*/\1/');; esac
  if [ -f "results/readout/$(basename $model)$tag/$win/$split/provenance.json" ]; then return; fi  # finished before
  RUN=$(.venv/bin/python scripts/track.py start --exp $exp --name "$name" --machine laptop)
  if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/run_readout.py --model $model --window $win --split $split "$@" > "results/freeze_$name.log" 2>&1; then
    .venv/bin/python scripts/track.py finish $RUN --status ok --outputs results/readout --result "$name"
  else
    .venv/bin/python scripts/track.py finish $RUN --status failed --outputs "results/freeze_$name.log" --result "see log"
  fi
}
# R2: late dev S-ctrl (disclosed: test rows preceded these)
for spec in videomae-base:k400 videomae-base:m2 videomae-base:m4 videomae-base-short-ssv2:ssv2 videomae-base-short-ssv2:m2 \
            videomae-base-short-ssv2:m4 videomae-base-ssv2:ssv2 videomae-base-ssv2:m2 videomae-base-ssv2:m4 \
            videomae-large:k400 videomae-large:m2 videomae-large:m4; do
  m=${spec%%:*}; w=${spec##*:}
  rr E4 "dev-late-sctrl-$m-$w" $m $w dev --sctrl --tag _a1
done
# export 100% checkpoints (wait for pi_a-s2)
for a in pi_star pi_ctrl pi_a; do for s in 0 1 2; do
  while [ ! -f checkpoints/intervention/full/$a-s$s/done.json ]; do sleep 60; done
  [ -d checkpoints/students_hf/$a-s$s-40k ] || .venv/bin/python scripts/export_student.py --weights checkpoints/intervention/full/$a-s$s/weights_step40000.pt --out checkpoints/students_hf/$a-s$s-40k
done; done
S=checkpoints/students_hf
# R1(b) inversion guard: dev m4 S-ctrl of each arm's seed-0 100% checkpoint
for a in pi_star pi_ctrl pi_a; do rr E9 "dev-guard-$a-s0-m4" $S/$a-s0-40k m4 dev --sctrl --tag _a1; done
# R1(a) intervention statistic on the primary sets (test), S-ctrl descriptive
for m in vits-step0 pi_star-s0-40k pi_star-s1-40k pi_star-s2-40k pi_ctrl-s0-40k pi_ctrl-s1-40k pi_ctrl-s2-40k; do
  for w in m4 m2 m8; do rr E9 "test-ps-$m-$w" $S/$m $w test --subset docs/results/E1/primary_set_$w.txt --sctrl; done
done
for s in 0 1 2; do rr E9 "test-ps-pi_a-s$s-40k-m4" $S/pi_a-s$s-40k m4 test --subset docs/results/E1/primary_set_m4.txt --sctrl; done
# R1(c) full-test m4 rows for the (c) within-family fit
for m in vits-step0 pi_star-s0-40k pi_ctrl-s0-40k pi_a-s0-40k; do rr E9 "test-full-$m-m4" $S/$m m4 test --tag _full; done
echo ALL_DONE
